//! Terrain- and ionosphere-aware predicted observables for one ground receiver.
//!
//! For every satellite of the chosen constellations at every epoch of a window,
//! this writes one CSV row with:
//!
//! - whether terrain blocks it, from a horizon mask computed from SRTM tiles
//!   around the receiver;
//! - its azimuth and elevation;
//! - the predicted range, range rate and Doppler;
//! - the ionospheric slant delay from an IONEX map;
//! - the tropospheric slant delay.
//!
//! Satellite states come from an SP3 product. Times are GPST. Rows are written
//! for satellites above the ellipsoidal horizon; the two media delays are left
//! empty below `--media-min-elevation`, the lower limit of the Niell mapping.
//! `terrain_blocked` is left empty in an azimuth sector where every terrain
//! sample falls on a void, because the horizon there is unknown.
//!
//! ```text
//! cargo run --release -p sidereon-core --example terrain_aware_observables -- \
//!     --sp3 COD0MGXFIN_20240800000_01D_05M_ORB.SP3 \
//!     --ionex COD0OPSFIN_20240800000_01D_01H_GIM.INX \
//!     --hgt N33W119.hgt --hgt N33W118.hgt --hgt N34W119.hgt --hgt N34W118.hgt \
//!     --dted-dir dted \
//!     --receiver=-2493304.97980461,-4655214.78236173,3565497.67473755 \
//!     --start 2024-03-20T01:00:00 --end 2024-03-20T23:00:00 --step 30 \
//!     --output observables.csv --horizon-output horizon.csv
//! ```
//!
//! SRTM tiles are converted to DTED and opened with
//! `MmapTerrain::from_dted_tile_list`, and the horizon mask is computed with
//! `terrain_horizon::HorizonMask::compute` using bilinear terrain
//! interpolation and the embedded EGM96 1-degree geoid.
//!
//! `--repeat N` evaluates the horizon mask, the whole window and the first epoch
//! `N` more times and writes the wall time of each run to `--timings`.

use std::error::Error;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use sidereon_core::astro::time::civil::j2000_seconds;
use sidereon_core::atmosphere::{Ionex, MappingModel, Met};
use sidereon_core::data::{dted_tile_filename, hgt_to_dted, parse_skadi_tile_id};
use sidereon_core::ephemeris::Sp3;
use sidereon_core::frame::ItrfPositionM;
use sidereon_core::observables::{
    is_observable_state_gap, observable_media_corrections, predict_batch,
    ObservableIonosphereCorrection, ObservableMediaOptions, ObservableTroposphereCorrection,
    PredictOptions,
};
use sidereon_core::terrain::DtedInterpolation;
use sidereon_core::terrain_horizon::{
    HorizonCoveragePolicy, HorizonEarthModel, HorizonMask, HorizonMaskOptions, HorizonStation,
    HorizonVerdict,
};
use sidereon_core::terrain_store::{DtedTileListEntry, MmapTerrain};
use sidereon_core::{GnssSatelliteId, GnssSystem};

type BoxResult<T> = Result<T, Box<dyn Error>>;

const MAX_HORIZON_SAMPLES: usize = 10_000_000;
const MAX_EPOCHS: usize = 10_000_000;

struct Args {
    sp3: PathBuf,
    ionex: PathBuf,
    hgt: Vec<PathBuf>,
    dted_dir: PathBuf,
    receiver_ecef_m: [f64; 3],
    start_j2000_s: f64,
    end_j2000_s: f64,
    step_s: f64,
    systems: Vec<GnssSystem>,
    carrier_hz: f64,
    relative_humidity: f64,
    azimuth_step_deg: f64,
    min_range_m: f64,
    max_range_m: f64,
    range_step_m: f64,
    media_min_elevation_deg: f64,
    output: PathBuf,
    horizon_output: Option<PathBuf>,
    repeat: usize,
    timings: Option<PathBuf>,
}

/// One output row: a satellite above the ellipsoidal horizon at one epoch.
struct Row {
    epoch_j2000_s: f64,
    satellite: GnssSatelliteId,
    azimuth_deg: f64,
    elevation_deg: f64,
    horizon_deg: Option<f64>,
    terrain_blocked: HorizonVerdict,
    range_m: f64,
    range_rate_m_s: f64,
    doppler_hz: f64,
    iono_m: Option<f64>,
    tropo_m: Option<f64>,
}

/// Parsed products and the terrain store.
struct Inputs {
    sp3: Sp3,
    ionex: Ionex,
    terrain: MmapTerrain<'static>,
}

struct RepeatTimings {
    horizon_s: Vec<f64>,
    window_s: Vec<f64>,
    single_epoch_s: Vec<f64>,
}

fn main() -> BoxResult<()> {
    let args = parse_args(std::env::args().skip(1))?;

    let load_start = Instant::now();
    let inputs = load_inputs(&args)?;
    let load_s = load_start.elapsed().as_secs_f64();

    let horizon = horizon_mask(&inputs.terrain, &args)?;
    let epochs = window_epochs(&args)?;
    let satellites = selected_satellites(&inputs.sp3, &args.systems);
    let rows = observables(&inputs, &args, &horizon, &satellites, &epochs)?;
    write_rows(&args.output, &rows)?;
    if let Some(path) = &args.horizon_output {
        write_horizon(path, &horizon)?;
    }
    let blocked = rows
        .iter()
        .filter(|row| row.terrain_blocked == HorizonVerdict::Blocked)
        .count();
    println!(
        "{} epochs, {} satellites, {} rows above the horizon, {} blocked by terrain",
        epochs.len(),
        satellites.len(),
        rows.len(),
        blocked
    );

    if args.repeat > 0 {
        let timings = time_repeats(&inputs, &args, &satellites, &epochs, &rows)?;
        if let Some(path) = &args.timings {
            let json = serde_json::json!({
                "load_s": load_s,
                "horizon_s": timings.horizon_s,
                "window_s": timings.window_s,
                "single_epoch_s": timings.single_epoch_s,
                "window_epochs": epochs.len(),
                "satellites": satellites.len(),
                "rows": rows.len(),
            });
            fs::write(path, serde_json::to_string_pretty(&json)?)?;
        }
    }
    Ok(())
}

/// Evaluate the horizon mask, the full window and the first epoch `args.repeat`
/// times, checking that row counts match the initial run.
fn time_repeats(
    inputs: &Inputs,
    args: &Args,
    satellites: &[GnssSatelliteId],
    epochs: &[f64],
    rows: &[Row],
) -> BoxResult<RepeatTimings> {
    let first_epoch = &epochs[..epochs.len().min(1)];
    let first_epoch_repeats = epochs.first().map_or(1, |&first| {
        epochs.iter().take_while(|&&epoch| epoch == first).count()
    });
    let first_epoch_rows = epochs.first().map_or(0, |&first| {
        rows.iter()
            .take_while(|row| row.epoch_j2000_s == first)
            .count()
            / first_epoch_repeats
    });
    let capacity = args.repeat.min(1024);
    let mut horizon_s = Vec::with_capacity(capacity);
    let mut window_s = Vec::with_capacity(capacity);
    let mut single_epoch_s = Vec::with_capacity(capacity);
    for _ in 0..args.repeat {
        let start = Instant::now();
        let mask = horizon_mask(&inputs.terrain, args)?;
        horizon_s.push(start.elapsed().as_secs_f64());

        let start = Instant::now();
        let window = observables(inputs, args, &mask, satellites, epochs)?;
        window_s.push(start.elapsed().as_secs_f64());

        let start = Instant::now();
        let single = observables(inputs, args, &mask, satellites, first_epoch)?;
        single_epoch_s.push(start.elapsed().as_secs_f64());
        assert_eq!(window.len(), rows.len());
        assert_eq!(single.len(), first_epoch_rows);
    }
    Ok(RepeatTimings {
        horizon_s,
        window_s,
        single_epoch_s,
    })
}

/// Parse the SP3 and IONEX products and build the terrain store from SRTM HGT
/// tiles. Each tile is converted to DTED in `--dted-dir` once and reused.
fn load_inputs(args: &Args) -> BoxResult<Inputs> {
    let sp3 = Sp3::parse(&fs::read(&args.sp3)?)?;
    let ionex = Ionex::parse(&fs::read(&args.ionex)?)?;

    fs::create_dir_all(&args.dted_dir)?;
    let mut tiles = Vec::with_capacity(args.hgt.len());
    for path in &args.hgt {
        let (lat_index, lon_index) = parse_skadi_tile_id(&hgt_tile_id(path)?)?;
        let dted_path = args
            .dted_dir
            .join(dted_tile_filename(lat_index, lon_index)?);
        if !dted_path.exists() {
            fs::write(
                &dted_path,
                hgt_to_dted(lat_index, lon_index, &fs::read(path)?)?,
            )?;
        }
        tiles.push(DtedTileListEntry::from_indices(
            lat_index, lon_index, dted_path,
        ));
    }
    let terrain = MmapTerrain::from_dted_tile_list(&tiles)?;
    Ok(Inputs {
        sp3,
        ionex,
        terrain,
    })
}

/// Terrain horizon mask around the receiver using bilinear terrain
/// interpolation and the embedded EGM96 1-degree geoid.
fn horizon_mask(terrain: &MmapTerrain<'_>, args: &Args) -> BoxResult<HorizonMask> {
    let [x, y, z] = args.receiver_ecef_m;
    let station = HorizonStation::Itrf(ItrfPositionM::new(x, y, z)?);
    let mut options = HorizonMaskOptions::default();
    options.azimuth_step_deg = args.azimuth_step_deg;
    options.min_range_m = args.min_range_m;
    options.max_range_m = args.max_range_m;
    options.range_step_m = args.range_step_m;
    options.antenna_height_m = 0.0;
    options.earth_model = HorizonEarthModel::Wgs84Egm96OneDegree;
    options.interpolation = DtedInterpolation::Bilinear;
    options.coverage = HorizonCoveragePolicy::RequireComplete;
    Ok(HorizonMask::compute(terrain, station, &options)?)
}

/// Predict every satellite at every epoch, then add the media delays and the
/// terrain verdict for those above the horizon.
fn observables(
    inputs: &Inputs,
    args: &Args,
    horizon: &HorizonMask,
    satellites: &[GnssSatelliteId],
    epochs: &[f64],
) -> BoxResult<Vec<Row>> {
    let receiver = args.receiver_ecef_m;
    let mut requests = Vec::with_capacity(satellites.len() * epochs.len());
    for &epoch in epochs {
        for &satellite in satellites {
            requests.push((satellite, receiver, epoch));
        }
    }

    let mut prediction = PredictOptions::default();
    prediction.carrier_hz = args.carrier_hz;
    prediction.light_time = true;
    prediction.sagnac = true;

    let geodetic = horizon.observer_geodetic();
    let mut media = ObservableMediaOptions::default();
    media.troposphere = Some(ObservableTroposphereCorrection {
        met: Met::standard(geodetic.height_m, args.relative_humidity)?,
        mapping: MappingModel::Niell,
    });
    media.ionosphere = Some(ObservableIonosphereCorrection::Ionex(&inputs.ionex));

    let mut rows = Vec::new();
    for (&(satellite, _, epoch), predicted) in
        requests
            .iter()
            .zip(predict_batch(&inputs.sp3, &requests, prediction))
    {
        let predicted = match predicted {
            Ok(predicted) => predicted,
            // A satellite missing from the product at this epoch has no row.
            Err(error) if is_observable_state_gap(&error) => continue,
            Err(error) => return Err(error.into()),
        };
        if predicted.elevation_deg <= 0.0 {
            continue;
        }
        let (iono_m, tropo_m) = if predicted.elevation_deg >= args.media_min_elevation_deg {
            let delays = observable_media_corrections(
                geodetic,
                predicted.elevation_deg.to_radians(),
                predicted.azimuth_deg.to_radians(),
                epoch,
                args.carrier_hz,
                media,
            )?;
            (Some(delays.ionosphere_m), Some(delays.troposphere_m))
        } else {
            (None, None)
        };
        let sector = horizon.sector_at_azimuth_deg(predicted.azimuth_deg)?;
        rows.push(Row {
            epoch_j2000_s: epoch,
            satellite,
            azimuth_deg: predicted.azimuth_deg,
            elevation_deg: predicted.elevation_deg,
            horizon_deg: sector.status.elevation_deg(),
            terrain_blocked: horizon.verdict_deg(predicted.azimuth_deg, predicted.elevation_deg)?,
            range_m: predicted.geometric_range_m,
            range_rate_m_s: predicted.range_rate_m_s,
            doppler_hz: predicted.doppler_hz,
            iono_m,
            tropo_m,
        });
    }
    Ok(rows)
}

fn selected_satellites(sp3: &Sp3, systems: &[GnssSystem]) -> Vec<GnssSatelliteId> {
    sp3.satellites()
        .iter()
        .copied()
        .filter(|satellite| systems.contains(&satellite.system))
        .collect()
}

fn window_epochs(args: &Args) -> BoxResult<Vec<f64>> {
    let count = interval_count(
        args.start_j2000_s,
        args.end_j2000_s,
        args.step_s,
        MAX_EPOCHS,
        "--step",
    )?;
    Ok((0..count)
        .map(|step| args.start_j2000_s + step as f64 * args.step_s)
        .collect())
}

fn write_rows(path: &Path, rows: &[Row]) -> BoxResult<()> {
    let mut out = BufWriter::new(fs::File::create(path)?);
    writeln!(
        out,
        "epoch_j2000_s,satellite,azimuth_deg,elevation_deg,horizon_deg,terrain_blocked,\
         range_m,range_rate_m_s,doppler_hz,iono_m,tropo_m"
    )?;
    let optional = |value: Option<f64>| value.map_or_else(String::new, |v| v.to_string());
    let verdict = |verdict: HorizonVerdict| match verdict {
        HorizonVerdict::Blocked => "1",
        HorizonVerdict::Clear => "0",
        // `HorizonVerdict::Unknown` (and any future variant) leaves the field empty.
        _ => "",
    };
    for row in rows {
        writeln!(
            out,
            "{},{},{},{},{},{},{},{},{},{},{}",
            row.epoch_j2000_s,
            row.satellite,
            row.azimuth_deg,
            row.elevation_deg,
            row.horizon_deg.unwrap_or(f64::NAN),
            verdict(row.terrain_blocked),
            row.range_m,
            row.range_rate_m_s,
            row.doppler_hz,
            optional(row.iono_m),
            optional(row.tropo_m),
        )?;
    }
    Ok(out.flush()?)
}

fn write_horizon(path: &Path, horizon: &HorizonMask) -> BoxResult<()> {
    let mut out = BufWriter::new(fs::File::create(path)?);
    writeln!(out, "azimuth_deg,horizon_deg")?;
    for sector in horizon.sectors() {
        writeln!(
            out,
            "{},{}",
            sector.azimuth_deg,
            sector.status.elevation_deg().unwrap_or(f64::NAN)
        )?;
    }
    Ok(out.flush()?)
}

/// Skadi tile id (`N34W119`) from an `.hgt` file name.
fn hgt_tile_id(path: &Path) -> BoxResult<String> {
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .ok_or_else(|| format!("{} has no tile id", path.display()))?;
    Ok(stem.to_ascii_uppercase())
}

/// GPST `YYYY-MM-DDTHH:MM:SS` as seconds since J2000.
fn parse_epoch(text: &str) -> BoxResult<f64> {
    let fields: Vec<&str> = text.split(['-', 'T', ':']).collect();
    let [year, month, day, hour, minute, second] = fields[..] else {
        return Err(format!("expected YYYY-MM-DDTHH:MM:SS, got {text}").into());
    };
    Ok(j2000_seconds(
        year.parse()?,
        month.parse()?,
        day.parse()?,
        hour.parse()?,
        minute.parse()?,
        second.parse()?,
    ))
}

fn parse_args(tokens: impl IntoIterator<Item = String>) -> BoxResult<Args> {
    let mut sp3 = None;
    let mut ionex = None;
    let mut hgt = Vec::new();
    let mut dted_dir = None;
    let mut receiver = None;
    let mut start = None;
    let mut end = None;
    let mut output = None;
    let mut args = Args {
        sp3: PathBuf::new(),
        ionex: PathBuf::new(),
        hgt: Vec::new(),
        dted_dir: PathBuf::new(),
        receiver_ecef_m: [0.0; 3],
        start_j2000_s: 0.0,
        end_j2000_s: 0.0,
        step_s: 30.0,
        systems: vec![GnssSystem::Gps, GnssSystem::Galileo],
        carrier_hz: 1_575.42e6,
        relative_humidity: 0.7,
        azimuth_step_deg: 1.0,
        min_range_m: 300.0,
        max_range_m: 30_000.0,
        range_step_m: 30.0,
        media_min_elevation_deg: 3.0,
        output: PathBuf::new(),
        horizon_output: None,
        repeat: 0,
        timings: None,
    };

    let mut tokens = tokens.into_iter();
    while let Some(token) = tokens.next() {
        let (flag, inline) = match token.split_once('=') {
            Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
            None => (token, None),
        };
        let mut value = || -> BoxResult<String> {
            match inline.clone() {
                Some(value) => Ok(value),
                None => tokens
                    .next()
                    .ok_or_else(|| format!("{flag} needs a value").into()),
            }
        };
        match flag.as_str() {
            "--sp3" => sp3 = Some(PathBuf::from(value()?)),
            "--ionex" => ionex = Some(PathBuf::from(value()?)),
            "--hgt" => hgt.push(PathBuf::from(value()?)),
            "--dted-dir" => dted_dir = Some(PathBuf::from(value()?)),
            "--receiver" => {
                let parts = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<f64>, _>>()?;
                let [x, y, z] = parts[..] else {
                    return Err("--receiver takes X,Y,Z in metres".into());
                };
                receiver = Some([x, y, z]);
            }
            "--start" => start = Some(parse_epoch(&value()?)?),
            "--end" => end = Some(parse_epoch(&value()?)?),
            "--step" => args.step_s = value()?.parse()?,
            "--systems" => {
                args.systems = value()?
                    .chars()
                    .map(|letter| {
                        GnssSystem::from_letter(letter)
                            .ok_or_else(|| format!("unknown constellation {letter}"))
                    })
                    .collect::<Result<_, _>>()?;
            }
            "--carrier-hz" => args.carrier_hz = value()?.parse()?,
            "--humidity" => args.relative_humidity = value()?.parse()?,
            "--azimuth-step" => args.azimuth_step_deg = value()?.parse()?,
            "--min-range" => args.min_range_m = value()?.parse()?,
            "--max-range" => args.max_range_m = value()?.parse()?,
            "--range-step" => args.range_step_m = value()?.parse()?,
            "--media-min-elevation" => args.media_min_elevation_deg = value()?.parse()?,
            "--output" => output = Some(PathBuf::from(value()?)),
            "--horizon-output" => args.horizon_output = Some(PathBuf::from(value()?)),
            "--repeat" => args.repeat = value()?.parse()?,
            "--timings" => args.timings = Some(PathBuf::from(value()?)),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let missing = |name: &str| format!("{name} is required");
    args.sp3 = sp3.ok_or_else(|| missing("--sp3"))?;
    args.ionex = ionex.ok_or_else(|| missing("--ionex"))?;
    args.dted_dir = dted_dir.ok_or_else(|| missing("--dted-dir"))?;
    args.receiver_ecef_m = receiver.ok_or_else(|| missing("--receiver"))?;
    args.start_j2000_s = start.ok_or_else(|| missing("--start"))?;
    args.end_j2000_s = end.ok_or_else(|| missing("--end"))?;
    args.output = output.ok_or_else(|| missing("--output"))?;
    if hgt.is_empty() {
        return Err(missing("--hgt").into());
    }
    args.hgt = hgt;
    check_settings(&args)?;
    Ok(args)
}

/// Number of samples across `[start, end]` at spacing `step`, refusing
/// non-finite or oversized counts.
fn interval_count(
    start: f64,
    end: f64,
    step: f64,
    max_count: usize,
    flag: &str,
) -> BoxResult<usize> {
    if !(step.is_finite() && step > 0.0) {
        return Err(format!("{flag} must be a positive finite number, got {step}").into());
    }
    if !(start.is_finite() && end.is_finite() && start <= end) {
        return Err(format!("invalid interval [{start}, {end}] for {flag}").into());
    }
    let steps = ((end - start) / step).floor();
    if !steps.is_finite() || steps < 0.0 || steps >= max_count as f64 {
        return Err(format!("{flag} {step:?} exceeds {max_count} samples").into());
    }
    Ok(steps as usize + 1)
}

/// Number of azimuth bins and range samples for the horizon grid.
fn horizon_counts(args: &Args) -> BoxResult<(usize, usize)> {
    let step = args.azimuth_step_deg;
    if !(step.is_finite() && step > 0.0 && step <= 360.0) {
        return Err(format!("--azimuth-step must be in (0, 360], got {step}").into());
    }
    let raw_bins = (360.0 / step + 0.5).floor();
    if !raw_bins.is_finite() || raw_bins < 1.0 || raw_bins > MAX_HORIZON_SAMPLES as f64 {
        return Err(format!("--azimuth-step {step:?} exceeds {MAX_HORIZON_SAMPLES} bins").into());
    }
    let bins = raw_bins as usize;
    if !(args.min_range_m.is_finite()
        && args.max_range_m.is_finite()
        && 0.0 < args.min_range_m
        && args.min_range_m <= args.max_range_m)
    {
        return Err("--min-range and --max-range must satisfy 0 < min <= max".into());
    }
    let ranges = interval_count(
        args.min_range_m,
        args.max_range_m,
        args.range_step_m,
        MAX_HORIZON_SAMPLES,
        "--range-step",
    )?;
    if bins
        .checked_mul(ranges)
        .is_none_or(|n| n > MAX_HORIZON_SAMPLES)
    {
        return Err(format!("horizon grid exceeds {MAX_HORIZON_SAMPLES} samples").into());
    }
    Ok((bins, ranges))
}

/// Refuse settings that cannot produce valid observables or leave the window or
/// the horizon mask without a finite, bounded number of samples.
fn check_settings(args: &Args) -> BoxResult<()> {
    if !args.receiver_ecef_m.iter().all(|coord| coord.is_finite()) {
        return Err("--receiver coordinates must be finite".into());
    }
    if !(args.carrier_hz.is_finite() && args.carrier_hz > 0.0) {
        return Err(format!(
            "--carrier-hz must be positive and finite, got {}",
            args.carrier_hz
        )
        .into());
    }
    if !(args.relative_humidity.is_finite() && (0.0..=1.0).contains(&args.relative_humidity)) {
        return Err(format!(
            "--humidity must be in [0, 1], got {}",
            args.relative_humidity
        )
        .into());
    }
    if !args.media_min_elevation_deg.is_finite() {
        return Err(format!(
            "--media-min-elevation must be finite, got {}",
            args.media_min_elevation_deg
        )
        .into());
    }
    horizon_counts(args)?;
    if !(args.start_j2000_s.is_finite()
        && args.end_j2000_s.is_finite()
        && args.start_j2000_s <= args.end_j2000_s)
    {
        return Err("--end must not be before --start".into());
    }
    interval_count(
        args.start_j2000_s,
        args.end_j2000_s,
        args.step_s,
        MAX_EPOCHS,
        "--step",
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sidereon_core::frame::{geodetic_to_itrf, Wgs84Geodetic};
    use sidereon_core::terrain_horizon::{
        HorizonMaskError, HorizonSectorStatus, UnknownHorizonReason,
    };

    const JPLM_ECEF_M: [f64; 3] = [
        -2_493_304.979_804_61,
        -4_655_214.782_361_73,
        3_565_497.674_737_55,
    ];

    fn tokens(extra: &[&str]) -> Vec<String> {
        let mut all = vec![
            "--sp3",
            "orbits.sp3",
            "--ionex",
            "maps.inx",
            "--hgt",
            "N34W119.hgt",
            "--dted-dir",
            "dted",
            "--receiver=-2493304.97980461,-4655214.78236173,3565497.67473755",
            "--start",
            "2024-03-20T01:00:00",
            "--end",
            "2024-03-20T02:00:00",
            "--output",
            "observables.csv",
        ];
        all.extend_from_slice(extra);
        all.into_iter().map(String::from).collect()
    }

    #[test]
    fn default_settings_are_accepted() {
        let args = parse_args(tokens(&[])).unwrap();
        assert_eq!(window_epochs(&args).unwrap().len(), 121);
    }

    #[test]
    fn steps_that_give_no_finite_sampling_are_refused() {
        let min_pos = f64::MIN_POSITIVE.to_string();
        for extra in [
            vec!["--step", "0"],
            vec!["--step", "-30"],
            vec!["--step", "NaN"],
            vec!["--step", "1e-308"],
            vec!["--step", &min_pos],
            vec!["--step", "1e-10"],
            vec!["--range-step", "0"],
            vec!["--range-step", "-30"],
            vec!["--range-step", "1e-308"],
            vec!["--range-step", &min_pos],
            vec!["--range-step", "1e-10"],
            vec!["--azimuth-step", "0"],
            vec!["--azimuth-step", "-1"],
            vec!["--azimuth-step", "inf"],
            vec!["--azimuth-step", "720"],
            vec!["--azimuth-step", "1e-308"],
            vec!["--azimuth-step", &min_pos],
            vec!["--azimuth-step", "1e-10"],
            vec![
                "--azimuth-step",
                "0.001",
                "--min-range",
                "0",
                "--max-range",
                "100000",
                "--range-step",
                "1",
            ],
            vec![
                "--azimuth-step",
                "0.001",
                "--min-range",
                "1",
                "--max-range",
                "100000",
                "--range-step",
                "1",
            ],
            vec!["--min-range", "0"],
            vec!["--min-range", "-10"],
            vec!["--max-range", "NaN"],
            vec!["--min-range", "500", "--max-range", "400"],
        ] {
            assert!(
                parse_args(tokens(&extra)).is_err(),
                "{extra:?} was accepted"
            );
        }
    }

    #[test]
    fn invalid_carrier_humidity_and_media_elevation_are_refused() {
        for extra in [
            &["--carrier-hz", "0"][..],
            &["--carrier-hz", "-1575.42e6"],
            &["--carrier-hz", "NaN"],
            &["--carrier-hz", "inf"],
            &["--humidity", "-0.01"],
            &["--humidity", "1.01"],
            &["--humidity", "NaN"],
            &["--humidity", "inf"],
            &["--media-min-elevation", "NaN"],
            &["--media-min-elevation", "inf"],
            &["--media-min-elevation", "-inf"],
            &["--receiver=NaN,0,0"],
        ] {
            assert!(parse_args(tokens(extra)).is_err(), "{extra:?} was accepted");
        }
        assert!(parse_args(tokens(&["--humidity", "0"])).is_ok());
        assert!(parse_args(tokens(&["--humidity", "1"])).is_ok());
        assert!(parse_args(tokens(&["--media-min-elevation", "0"])).is_ok());
    }

    #[test]
    fn horizon_and_window_samplers_refuse_overflowing_steps_directly() {
        let terrain = MmapTerrain::from_dted_tile_list(&[]).unwrap();

        let mut args = parse_args(tokens(&[])).unwrap();
        args.azimuth_step_deg = f64::MIN_POSITIVE;
        assert!(horizon_mask(&terrain, &args).is_err());

        let mut args = parse_args(tokens(&[])).unwrap();
        args.range_step_m = f64::MIN_POSITIVE;
        assert!(horizon_mask(&terrain, &args).is_err());

        let mut args = parse_args(tokens(&[])).unwrap();
        args.step_s = f64::MIN_POSITIVE;
        assert!(window_epochs(&args).is_err());

        // Zero-width intervals still produce a single sample without looping.
        let mut args = parse_args(tokens(&["--end", "2024-03-20T01:00:00"])).unwrap();
        args.step_s = f64::MIN_POSITIVE;
        assert_eq!(window_epochs(&args).unwrap().len(), 1);
    }

    #[test]
    fn non_gap_predict_batch_errors_are_propagated() {
        let sp3 = Sp3::parse(
            concat!(
                "#dP2024  3 20  0  0  0.00000000       1 d+D   IGS20 FIT COD\n",
                "## 2306 259200.00000000   300.00000000 60389 0.0000000000000\n",
                "+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n",
                "++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n",
                "%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n",
                "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n",
                "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n",
                "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n",
                "%i    0    0    0    0      0      0      0      0         0\n",
                "%i    0    0    0    0      0      0      0      0         0\n",
                "*  2024  3 20  0  0  0.00000000\n",
                "PG01 -10814.532184  19731.805028 -14065.684957     15.944433\n",
                "EOF\n",
            )
            .as_bytes(),
        )
        .unwrap();
        let ionex = Ionex::parse(
            concat!(
                "     1.1                                                    IONEX VERSION / TYPE\n",
                "     1                                                      # OF MAPS IN FILE   \n",
                "  COSZ                                                      MAPPING FUNCTION    \n",
                "   450.0 450.0   0.0                                        HGT1 / HGT2 / DHGT  \n",
                "    60.0 -60.0-120.0                                        LAT1 / LAT2 / DLAT  \n",
                "  -180.0 180.0 180.0                                        LON1 / LON2 / DLON  \n",
                "    -1                                                      EXPONENT            \n",
                "  6371.0                                                    BASE RADIUS         \n",
                "     2                                                      MAP DIMENSION       \n",
                "                                                            END OF HEADER       \n",
                "     1                                                      START OF TEC MAP    \n",
                "  2024     3    20     0     0     0                        EPOCH OF CURRENT MAP\n",
                "    60.0-180.0 180.0 180.0 450.0                            LAT/LON1/LON2/DLON/H\n",
                "  100  100  100\n",
                "   -60.0-180.0 180.0 180.0 450.0                            LAT/LON1/LON2/DLON/H\n",
                "  100  100  100\n",
                "     1                                                      END OF TEC MAP      \n",
            )
            .as_bytes(),
        )
        .unwrap();
        let inputs = Inputs {
            sp3,
            ionex,
            terrain: MmapTerrain::from_dted_tile_list(&[]).unwrap(),
        };
        let mut args = parse_args(tokens(&[])).unwrap();
        let mut options = HorizonMaskOptions::default();
        options.azimuth_step_deg = 90.0;
        options.min_range_m = 300.0;
        options.max_range_m = 300.0;
        options.coverage = HorizonCoveragePolicy::AllowPartial;
        let station = HorizonStation::Itrf(
            ItrfPositionM::new(JPLM_ECEF_M[0], JPLM_ECEF_M[1], JPLM_ECEF_M[2]).unwrap(),
        );
        let horizon = HorizonMask::compute(&inputs.terrain, station, &options).unwrap();
        let g01 = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let g02 = GnssSatelliteId::new(GnssSystem::Gps, 2).unwrap();
        let epoch = args.start_j2000_s;

        // Data gaps (unknown satellite, out-of-range epoch) are skipped.
        assert!(observables(&inputs, &args, &horizon, &[g01, g02], &[epoch])
            .unwrap()
            .is_empty());

        // Non-gap prediction errors (e.g. non-positive or NaN carrier_hz) fail.
        args.carrier_hz = 0.0;
        assert!(observables(&inputs, &args, &horizon, &[g01], &[epoch]).is_err());

        args.carrier_hz = f64::NAN;
        assert!(observables(&inputs, &args, &horizon, &[g01], &[epoch]).is_err());
    }

    #[test]
    fn an_end_before_the_start_is_refused() {
        assert!(parse_args(tokens(&["--end", "2024-03-20T00:59:59"])).is_err());
        assert!(parse_args(tokens(&["--end", "2024-03-20T00:59:59", "--repeat", "1"])).is_err());
        assert!(parse_args(tokens(&["--end", "2024-03-20T01:00:00"])).is_ok());
    }

    #[test]
    fn a_bin_of_void_samples_has_an_unknown_horizon() {
        let dted_path = std::env::temp_dir().join(format!(
            "terrain-aware-observables-void-{}.dt2",
            std::process::id()
        ));
        // 3x3 postings over N34..35, W119..118: south and middle rows 500 m,
        // north row (35.0 deg) void. Bilinear cells north of 34.5 deg touch
        // the north void row, while cells south of 34.5 deg are known.
        synthetic_dted_tile_rows(
            &dted_path,
            b"1190000W",
            b"0340000N",
            &[Some(500), Some(500), None],
        );
        let terrain = MmapTerrain::from_dted_tile_list(&[DtedTileListEntry::from_indices(
            34,
            -119,
            dted_path.clone(),
        )])
        .unwrap();
        let _ = fs::remove_file(&dted_path);

        let station = geodetic_to_itrf(
            Wgs84Geodetic::new(34.5_f64.to_radians(), (-118.5_f64).to_radians(), 200.0).unwrap(),
        )
        .unwrap();
        let mut args = parse_args(tokens(&[
            "--azimuth-step",
            "180",
            "--min-range",
            "300",
            "--max-range",
            "600",
            "--range-step",
            "300",
        ]))
        .unwrap();
        args.receiver_ecef_m = station.as_array();

        let horizon = horizon_mask(&terrain, &args).unwrap();
        assert_eq!(horizon.len(), 2);
        assert_eq!(
            horizon.sectors()[0].status,
            HorizonSectorStatus::Unknown(UnknownHorizonReason::AllSamplesVoid)
        );
        assert_eq!(horizon.sectors()[0].status.elevation_deg(), None);
        assert_eq!(
            horizon.verdict_deg(0.0, 10.0).unwrap(),
            HorizonVerdict::Unknown
        );

        let south_deg = horizon.sectors()[1].status.elevation_deg().unwrap();
        assert!(south_deg.is_finite());
        assert_eq!(
            horizon.verdict_deg(180.0, 90.0).unwrap(),
            HorizonVerdict::Clear
        );
        assert_eq!(
            horizon.verdict_deg(180.0, south_deg - 1.0).unwrap(),
            HorizonVerdict::Blocked
        );

        let horizon_path = std::env::temp_dir().join(format!(
            "terrain-aware-observables-void-horizon-{}.csv",
            std::process::id()
        ));
        write_horizon(&horizon_path, &horizon).unwrap();
        let text = fs::read_to_string(&horizon_path).unwrap();
        fs::remove_file(&horizon_path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "azimuth_deg,horizon_deg");
        assert_eq!(lines[1], "0,NaN");
        assert_eq!(lines[2], format!("180,{south_deg}"));
    }

    #[test]
    fn a_sample_outside_the_loaded_tiles_is_an_error() {
        let dted_path = std::env::temp_dir().join(format!(
            "terrain-aware-observables-missing-{}.dt2",
            std::process::id()
        ));
        synthetic_dted_tile(&dted_path, b"1190000W", b"0340000N", 500);
        let terrain = MmapTerrain::from_dted_tile_list(&[DtedTileListEntry::from_indices(
            34,
            -119,
            dted_path.clone(),
        )])
        .unwrap();
        let _ = fs::remove_file(&dted_path);

        let station = geodetic_to_itrf(
            Wgs84Geodetic::new(34.25_f64.to_radians(), (-118.001_f64).to_radians(), 200.0).unwrap(),
        )
        .unwrap();
        let mut args = parse_args(tokens(&[
            "--azimuth-step",
            "90",
            "--min-range",
            "300",
            "--max-range",
            "600",
            "--range-step",
            "300",
        ]))
        .unwrap();
        args.receiver_ecef_m = station.as_array();

        let err = horizon_mask(&terrain, &args).unwrap_err();
        let mask_err = err.downcast_ref::<HorizonMaskError>().unwrap();
        assert!(
            matches!(
                mask_err,
                HorizonMaskError::MissingTile {
                    lat_index: 34,
                    lon_index: -118,
                    ..
                }
            ),
            "unexpected error: {mask_err}"
        );
    }

    #[test]
    fn an_unknown_verdict_is_written_empty() {
        let row = |horizon_deg, terrain_blocked| Row {
            epoch_j2000_s: 0.0,
            satellite: GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap(),
            azimuth_deg: 90.0,
            elevation_deg: 10.0,
            horizon_deg,
            terrain_blocked,
            range_m: 2.0e7,
            range_rate_m_s: 0.0,
            doppler_hz: 0.0,
            iono_m: None,
            tropo_m: None,
        };
        let path = std::env::temp_dir().join(format!(
            "terrain-aware-observables-{}.csv",
            std::process::id()
        ));
        write_rows(
            &path,
            &[
                row(None, HorizonVerdict::Unknown),
                row(Some(20.0), HorizonVerdict::Blocked),
                row(Some(5.0), HorizonVerdict::Clear),
            ],
        )
        .unwrap();
        let text = fs::read_to_string(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let horizons: Vec<&str> = text
            .lines()
            .skip(1)
            .map(|line| line.split(',').nth(4).unwrap())
            .collect();
        let verdicts: Vec<&str> = text
            .lines()
            .skip(1)
            .map(|line| line.split(',').nth(5).unwrap())
            .collect();
        assert_eq!(horizons, ["NaN", "20", "5"]);
        assert_eq!(verdicts, ["", "1", "0"]);
    }

    fn synthetic_dted_tile(path: &Path, lon_origin: &[u8; 8], lat_origin: &[u8; 8], height_m: i16) {
        synthetic_dted_tile_rows(
            path,
            lon_origin,
            lat_origin,
            &[Some(height_m), Some(height_m)],
        );
    }

    fn synthetic_dted_tile_rows(
        path: &Path,
        lon_origin: &[u8; 8],
        lat_origin: &[u8; 8],
        lat_heights_m: &[Option<i16>],
    ) {
        const DATA_OFFSET: usize = 3428;
        const DATA_SENTINEL: u8 = 0xAA;
        const DTED_VOID_RAW: u16 = 0xFFFF;
        let count = lat_heights_m.len();
        let count_tag = format!("{count:04}");
        let mut bytes = vec![b' '; DATA_OFFSET];
        bytes[0..4].copy_from_slice(b"UHL1");
        bytes[4..12].copy_from_slice(lon_origin);
        bytes[12..20].copy_from_slice(lat_origin);
        bytes[47..51].copy_from_slice(count_tag.as_bytes());
        bytes[51..55].copy_from_slice(count_tag.as_bytes());
        for lon_index in 0..count as u32 {
            let mut block = vec![0u8; 8 + 2 * count + 4];
            block[0] = DATA_SENTINEL;
            block[1..4].copy_from_slice(&lon_index.to_be_bytes()[1..4]);
            block[4..6].copy_from_slice(&(lon_index as u16).to_be_bytes());
            for (lat_idx, height) in lat_heights_m.iter().enumerate() {
                let raw = match height {
                    Some(h) if *h >= 0 => (*h as u16).to_be_bytes(),
                    Some(h) => (0x8000u16 | h.unsigned_abs()).to_be_bytes(),
                    None => DTED_VOID_RAW.to_be_bytes(),
                };
                let off = 8 + 2 * lat_idx;
                block[off..off + 2].copy_from_slice(&raw);
            }
            let checksum_off = 8 + 2 * count;
            let checksum = block[..checksum_off]
                .iter()
                .fold(0i32, |acc, &byte| acc + i32::from(byte));
            block[checksum_off..checksum_off + 4].copy_from_slice(&checksum.to_be_bytes());
            bytes.extend(block);
        }
        fs::write(path, bytes).unwrap();
    }

    fn rising_orbit_inputs() -> Inputs {
        use std::fmt::Write as _;

        let norm = (JPLM_ECEF_M[0] * JPLM_ECEF_M[0]
            + JPLM_ECEF_M[1] * JPLM_ECEF_M[1]
            + JPLM_ECEF_M[2] * JPLM_ECEF_M[2])
            .sqrt();
        let u = [
            JPLM_ECEF_M[0] / norm,
            JPLM_ECEF_M[1] / norm,
            JPLM_ECEF_M[2] / norm,
        ];
        let v_raw = [u[1], -u[0], 0.0];
        let v_norm = (v_raw[0] * v_raw[0] + v_raw[1] * v_raw[1]).sqrt();
        let v = [v_raw[0] / v_norm, v_raw[1] / v_norm, 0.0];

        let mut sp3_text = String::from(concat!(
            "#dP2024  3 20  0  0  0.00000000      25 d+D   IGS20 FIT COD\n",
            "## 2306 259200.00000000   900.00000000 60389 0.0000000000000\n",
            "+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n",
            "++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n",
            "%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n",
            "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n",
            "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n",
            "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n",
            "%i    0    0    0    0      0      0      0      0         0\n",
            "%i    0    0    0    0      0      0      0      0         0\n",
        ));
        for step in 0..25 {
            let minutes = step * 15;
            let hour = minutes / 60;
            let minute = minutes % 60;
            let angle = (150.0 - 6.0 * step as f64).to_radians();
            let (sin_a, cos_a) = libm::sincos(angle);
            let r_km = 26_560.0;
            let x = r_km * (cos_a * u[0] + sin_a * v[0]);
            let y = r_km * (cos_a * u[1] + sin_a * v[1]);
            let z = r_km * (cos_a * u[2] + sin_a * v[2]);
            writeln!(sp3_text, "*  2024  3 20 {hour:2} {minute:2}  0.00000000").unwrap();
            writeln!(sp3_text, "PG01{x:14.6}{y:14.6}{z:14.6}{:14.6}", 0.0).unwrap();
        }
        sp3_text.push_str("EOF\n");
        let sp3 = Sp3::parse(sp3_text.as_bytes()).unwrap();

        let ionex = Ionex::parse(
            concat!(
                "     1.1                                                    IONEX VERSION / TYPE\n",
                "     2                                                      # OF MAPS IN FILE   \n",
                "  COSZ                                                      MAPPING FUNCTION    \n",
                "   450.0 450.0   0.0                                        HGT1 / HGT2 / DHGT  \n",
                "    60.0 -60.0-120.0                                        LAT1 / LAT2 / DLAT  \n",
                "  -180.0 180.0 180.0                                        LON1 / LON2 / DLON  \n",
                "    -1                                                      EXPONENT            \n",
                "  6371.0                                                    BASE RADIUS         \n",
                "     2                                                      MAP DIMENSION       \n",
                "                                                            END OF HEADER       \n",
                "     1                                                      START OF TEC MAP    \n",
                "  2024     3    20     0     0     0                        EPOCH OF CURRENT MAP\n",
                "    60.0-180.0 180.0 180.0 450.0                            LAT/LON1/LON2/DLON/H\n",
                "  100  100  100\n",
                "   -60.0-180.0 180.0 180.0 450.0                            LAT/LON1/LON2/DLON/H\n",
                "  100  100  100\n",
                "     1                                                      END OF TEC MAP      \n",
                "     2                                                      START OF TEC MAP    \n",
                "  2024     3    20     6     0     0                        EPOCH OF CURRENT MAP\n",
                "    60.0-180.0 180.0 180.0 450.0                            LAT/LON1/LON2/DLON/H\n",
                "  100  100  100\n",
                "   -60.0-180.0 180.0 180.0 450.0                            LAT/LON1/LON2/DLON/H\n",
                "  100  100  100\n",
                "     2                                                      END OF TEC MAP      \n",
            )
            .as_bytes(),
        )
        .unwrap();

        let dted_path = std::env::temp_dir().join(format!(
            "terrain-aware-observables-repeat-{}.dt2",
            std::process::id()
        ));
        synthetic_dted_tile(&dted_path, b"1190000W", b"0340000N", 100);
        let terrain = MmapTerrain::from_dted_tile_list(&[DtedTileListEntry::from_indices(
            34,
            -119,
            dted_path.clone(),
        )])
        .unwrap();
        let _ = fs::remove_file(&dted_path);
        Inputs {
            sp3,
            ionex,
            terrain,
        }
    }

    #[test]
    fn repeat_timings_handle_empty_first_epoch() {
        let inputs = rising_orbit_inputs();
        let args = parse_args(tokens(&[
            "--start",
            "2024-03-20T01:00:00",
            "--end",
            "2024-03-20T05:00:00",
            "--step",
            "14400",
            "--azimuth-step",
            "90",
            "--min-range",
            "300",
            "--max-range",
            "600",
            "--range-step",
            "300",
            "--repeat",
            "2",
        ]))
        .unwrap();
        let horizon = horizon_mask(&inputs.terrain, &args).unwrap();
        let epochs = window_epochs(&args).unwrap();
        assert_eq!(epochs.len(), 2);
        let g01 = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();

        // First epoch has zero satellites above the horizon while the second has one.
        let rows = observables(&inputs, &args, &horizon, &[g01], &epochs).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].epoch_j2000_s, epochs[1]);
        let timings = time_repeats(&inputs, &args, &[g01], &epochs, &rows).unwrap();
        assert_eq!(timings.horizon_s.len(), 2);
        assert_eq!(timings.window_s.len(), 2);
        assert_eq!(timings.single_epoch_s.len(), 2);

        // Empty selection produces zero rows across the entire window.
        let empty = observables(&inputs, &args, &horizon, &[], &epochs).unwrap();
        assert!(empty.is_empty());
        let timings = time_repeats(&inputs, &args, &[], &epochs, &empty).unwrap();
        assert_eq!(timings.single_epoch_s.len(), 2);

        // Non-empty first epoch and duplicated first-epoch timestamps also pass.
        let visible_epochs = vec![epochs[1]];
        let visible_rows = observables(&inputs, &args, &horizon, &[g01], &visible_epochs).unwrap();
        assert_eq!(visible_rows.len(), 1);
        let timings = time_repeats(&inputs, &args, &[g01], &visible_epochs, &visible_rows).unwrap();
        assert_eq!(timings.single_epoch_s.len(), 2);

        let dup_epochs = vec![epochs[1], epochs[1]];
        let dup_rows = observables(&inputs, &args, &horizon, &[g01], &dup_epochs).unwrap();
        assert_eq!(dup_rows.len(), 2);
        let timings = time_repeats(&inputs, &args, &[g01], &dup_epochs, &dup_rows).unwrap();
        assert_eq!(timings.single_epoch_s.len(), 2);
    }
}
