//! Self-contained benchmarks for the five workflow hot paths:
//! 1. Predicted observables with ionosphere and troposphere (`predict_batch` +
//!    `observable_media_corrections` over SP3 and IONEX).
//! 2. Close approaches between satellites with collision probability
//!    (`find_tca_candidates` + `tca_collision_probability`).
//! 3. Loading SRTM HGT through DTED into a terrain store alongside SP3 and
//!    IONEX parsing (`hgt_to_dted`, `dted_tile_list_to_mmap_store`,
//!    `MmapTerrain::from_vec`, `MmapTerrain::from_dted_tile_list`, `Sp3::parse`,
//!    `Ionex::parse`).
//! 4. SGP4 catalog propagation (`propagate_batch`).
//! 5. Catalog screening (`screen_tca_candidates_serial`).

use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

use sidereon_core::astro::conjunction::PcMethod;
use sidereon_core::astro::sgp4::{
    propagate_batch, ElementSet, JulianDate, MinutesSinceEpoch, Satellite,
};
use sidereon_core::astro::tca::{
    find_tca_candidates, screen_tca_candidates_serial, tca_collision_probability, TcaFinderOptions,
    TcaPcOptions,
};
use sidereon_core::atmosphere::Ionex;
use sidereon_core::constants::F_L1_HZ;
use sidereon_core::data::hgt_to_dted;
use sidereon_core::ephemeris::Sp3;
use sidereon_core::frame::Wgs84Geodetic;
use sidereon_core::observables::{
    observable_media_corrections, predict_batch, ObservableIonosphereCorrection,
    ObservableMediaOptions, ObservableTroposphereCorrection, PredictOptions, PredictRequest,
};
use sidereon_core::terrain_store::{dted_tile_list_to_mmap_store, DtedTileListEntry, MmapTerrain};
use sidereon_core::{GnssSatelliteId, GnssSystem};

fn synthetic_sp3_bytes() -> Vec<u8> {
    let mut s = String::with_capacity(64 * 1024);
    let n_epochs = 24usize;
    let n_sats = 16usize;
    writeln!(
        s,
        "#cP2024  3 20  0  0  0.00000000     {n_epochs:3} u+U   IGS20 FIT  SYN"
    )
    .expect("format SP3 line 1");
    writeln!(
        s,
        "## 2306 259200.00000000   300.00000000 60389 0.0000000000000"
    )
    .expect("format SP3 line 2");
    write!(s, "+   {n_sats:2}   ").expect("format SP3 sat header");
    for prn in 1..=17 {
        if prn <= n_sats {
            write!(s, "G{prn:02}").expect("format PRN");
        } else {
            write!(s, "  0").expect("format pad PRN");
        }
    }
    writeln!(s).expect("newline");
    for _ in 0..4 {
        writeln!(
            s,
            "+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0"
        )
        .expect("pad + line");
    }
    write!(s, "++       ").expect("format ++ line");
    for prn in 1..=17 {
        if prn <= n_sats {
            write!(s, "  4").expect("acc code");
        } else {
            write!(s, "  0").expect("pad acc code");
        }
    }
    writeln!(s).expect("newline");
    for _ in 0..4 {
        writeln!(
            s,
            "++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0"
        )
        .expect("pad ++ line");
    }
    writeln!(
        s,
        "%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc"
    )
    .expect("%c line 1");
    writeln!(
        s,
        "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc"
    )
    .expect("%c line 2");
    writeln!(
        s,
        "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000"
    )
    .expect("%f line 1");
    writeln!(
        s,
        "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000"
    )
    .expect("%f line 2");
    writeln!(
        s,
        "%i    0    0    0    0      0      0      0      0         0"
    )
    .expect("%i line 1");
    writeln!(
        s,
        "%i    0    0    0    0      0      0      0      0         0"
    )
    .expect("%i line 2");
    for _ in 0..4 {
        writeln!(s, "/* synthetic SP3 benchmark product").expect("comment");
    }

    let radius_km = 26_560.0_f64;
    let omega = core::f64::consts::TAU / 43_082.0;
    for ep in 0..n_epochs {
        let total_min = ep * 5;
        let hour = total_min / 60;
        let min = total_min % 60;
        let t_s = (total_min * 60) as f64;
        writeln!(s, "*  2024  3 20 {hour:2} {min:2}  0.00000000").expect("epoch line");
        for prn in 1..=n_sats {
            let plane = (prn % 6) as f64 * (core::f64::consts::TAU / 6.0);
            let u = omega * t_s + (prn as f64) * 0.4;
            let inc = 55.0_f64.to_radians();
            let x_orb = radius_km * libm::cos(u);
            let y_orb = radius_km * libm::sin(u);
            let x = x_orb * libm::cos(plane) - y_orb * libm::cos(inc) * libm::sin(plane);
            let y = x_orb * libm::sin(plane) + y_orb * libm::cos(inc) * libm::cos(plane);
            let z = y_orb * libm::sin(inc);
            let clk = 12.345678 + 0.001 * (prn as f64);
            writeln!(s, "PG{prn:02}{x:14.6}{y:14.6}{z:14.6}{clk:14.6}").expect("P line");
        }
    }
    writeln!(s, "EOF").expect("EOF");
    s.into_bytes()
}

fn ionex_record(data: &str, label: &str) -> String {
    format!("{data:<60}{label:<20}\n")
}

fn synthetic_ionex_bytes() -> Vec<u8> {
    let mut text = String::with_capacity(64 * 1024);
    text.push_str(&ionex_record(
        "     1.0            I                   GPS",
        "IONEX VERSION / TYPE",
    ));
    text.push_str(&ionex_record("     3", "# OF MAPS IN FILE"));
    text.push_str(&ionex_record("  80.0 -80.0 -10.0", "LAT1 / LAT2 / DLAT"));
    text.push_str(&ionex_record("-180.0 180.0  10.0", "LON1 / LON2 / DLON"));
    text.push_str(&ionex_record(" 450.0 450.0   0.0", "HGT1 / HGT2 / DHGT"));
    text.push_str(&ionex_record("6371.0", "BASE RADIUS"));
    text.push_str(&ionex_record("    -1", "EXPONENT"));
    text.push_str(&ionex_record("", "END OF HEADER"));

    for map in 1..=3 {
        let hour = (map - 1) * 2;
        text.push_str(&ionex_record(&format!("{map:6}"), "START OF TEC MAP"));
        text.push_str(&ionex_record(
            &format!("  2024     3    20    {hour:2}     0     0"),
            "EPOCH OF CURRENT MAP",
        ));
        for lat_idx in 0..17 {
            let lat = 80.0 - (lat_idx as f64) * 10.0;
            text.push_str(&ionex_record(
                &format!("  {lat:6.1}-180.0 180.0  10.0 450.0"),
                "LAT/LON1/LON2/DLON/H",
            ));
            for row_chunk in 0..3 {
                let start = row_chunk * 16;
                let end = (start + 16).min(37);
                for lon_idx in start..end {
                    let val = 100 + ((lat_idx * 7 + lon_idx * 3 + map * 11) % 250);
                    write!(text, "{val:5}").expect("tec cell");
                }
                text.push('\n');
            }
        }
        text.push_str(&ionex_record(&format!("{map:6}"), "END OF TEC MAP"));
    }
    text.push_str(&ionex_record("", "END OF FILE"));
    text.into_bytes()
}

fn synthetic_satellites(count: usize, base_mean_motion: f64) -> Vec<Satellite> {
    (0..count)
        .map(|i| {
            let elements = ElementSet {
                epoch: JulianDate(2_460_389.5, 0.0),
                bstar: 1.5e-4,
                mean_motion_dot: None,
                mean_motion_double_dot: None,
                eccentricity: 0.001 + (i % 10) as f64 * 0.0005,
                argument_of_perigee_deg: (i as f64 * 29.0) % 360.0,
                inclination_deg: 51.6 + (i % 12) as f64 * 2.5,
                mean_anomaly_deg: (i as f64 * 137.5) % 360.0,
                mean_motion_rev_per_day: base_mean_motion + (i as f64) * 0.015,
                right_ascension_deg: (i as f64 * 19.0) % 360.0,
                catalog_number: Some((i + 1) as u32),
                omm_epoch_days: None,
            };
            Satellite::from_elements(&elements).expect("valid synthetic satellite")
        })
        .collect()
}

fn main() {
    let sp3_bytes = synthetic_sp3_bytes();
    let ionex_bytes = synthetic_ionex_bytes();
    let sp3 = Sp3::parse(&sp3_bytes).expect("parse synthetic SP3");
    let ionex = Ionex::parse(&ionex_bytes).expect("parse synthetic IONEX");

    // Path 1: predicted observables + media corrections
    let rx_ecef = [-2_493_000.0, -4_655_000.0, 3_565_000.0];
    let rx_geo = Wgs84Geodetic::new(34.2_f64.to_radians(), (-118.2_f64).to_radians(), 300.0)
        .expect("valid receiver geodetic");
    let t0 = sp3.epochs_j2000_seconds()[4];
    let mut requests: Vec<PredictRequest> = Vec::with_capacity(16 * 120);
    for step in 0..120 {
        let t = t0 + (step as f64) * 30.0;
        for prn in 1..=16u8 {
            let sat = GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid prn");
            requests.push((sat, rx_ecef, t));
        }
    }
    let mut media_opts = ObservableMediaOptions::default();
    media_opts.troposphere = Some(ObservableTroposphereCorrection::default());
    media_opts.ionosphere = Some(ObservableIonosphereCorrection::Ionex(&ionex));

    let t_start = Instant::now();
    let preds = black_box(predict_batch(
        black_box(&sp3),
        black_box(&requests),
        PredictOptions::default(),
    ));
    let mut media_count = 0usize;
    for (pred, &(_, _, epoch_s)) in preds.iter().zip(&requests) {
        if let Ok(obs) = pred {
            if obs.elevation_deg > 5.0 {
                let _ = black_box(
                    observable_media_corrections(
                        rx_geo,
                        obs.elevation_deg.to_radians(),
                        obs.azimuth_deg.to_radians(),
                        epoch_s,
                        F_L1_HZ,
                        media_opts,
                    )
                    .expect("media corrections"),
                );
                media_count += 1;
            }
        }
    }
    println!(
        "path1_observables_media: {:.3} ms ({} requests, {} media rows)",
        t_start.elapsed().as_secs_f64() * 1000.0,
        requests.len(),
        media_count
    );

    // Path 2: close approaches + Pc
    let cluster = synthetic_satellites(10, 15.1);
    let win_start = JulianDate(2_460_389.5, 0.0);
    let win_end = JulianDate(2_460_390.5, 0.0);
    let pc_opts = TcaPcOptions::with_default_covariance(0.02, PcMethod::Alfano2005);

    let t_start = Instant::now();
    let mut pairwise_count = 0usize;
    for i in 0..cluster.len() {
        for j in (i + 1)..cluster.len() {
            let cands = find_tca_candidates(
                &cluster[i],
                &cluster[j],
                win_start,
                win_end,
                TcaFinderOptions::default(),
            )
            .expect("pairwise TCA");
            for c in cands {
                let _ = black_box(tca_collision_probability(c, pc_opts).expect("Pc"));
                pairwise_count += 1;
            }
        }
    }
    let pairwise_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    println!("path2_close_approaches_pc: {pairwise_ms:.3} ms ({pairwise_count} approaches)");

    // Path 3: HGT -> DTED -> MmapTerrain + SP3 + IONEX parse
    let mut hgt = vec![0u8; 3601 * 3601 * 2];
    let (hgt_chunks, _) = hgt.as_chunks_mut::<2>();
    for (idx, chunk) in hgt_chunks.iter_mut().enumerate() {
        let elev = ((idx % 2000) as i16) - 50;
        *chunk = elev.to_be_bytes();
    }
    let t_start = Instant::now();
    let _ = black_box(Sp3::parse(black_box(&sp3_bytes)).expect("parse SP3"));
    let _ = black_box(Ionex::parse(black_box(&ionex_bytes)).expect("parse IONEX"));
    let dted = black_box(hgt_to_dted(34, -119, black_box(&hgt)).expect("hgt_to_dted"));
    let tmp_dir = std::env::temp_dir().join(format!("sidereon_bench_p3_{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);
    let dted_path = tmp_dir.join("n34_w119.dt2");
    fs::write(&dted_path, &dted).expect("write temp DTED");
    let entries = [DtedTileListEntry::from_indices(34, -119, &dted_path)];
    let store_bytes = black_box(dted_tile_list_to_mmap_store(&entries).expect("build store"));
    let _ = black_box(MmapTerrain::from_vec(store_bytes).expect("open from_vec"));
    let _ =
        black_box(MmapTerrain::from_dted_tile_list(&entries).expect("open from_dted_tile_list"));
    let _ = fs::remove_dir_all(&tmp_dir);
    println!(
        "path3_load_terrain_products: {:.3} ms (1 SRTM1 tile + SP3 + IONEX)",
        t_start.elapsed().as_secs_f64() * 1000.0
    );

    // Path 4: SGP4 catalog batch propagation
    let catalog = synthetic_satellites(200, 14.5);
    let times: Vec<MinutesSinceEpoch> = (0..240).map(|m| MinutesSinceEpoch(m as f64)).collect();
    let t_start = Instant::now();
    let arcs = black_box(propagate_batch(black_box(&catalog), black_box(&times)));
    println!(
        "path4_sgp4_catalog: {:.3} ms ({} sats x {} epochs)",
        t_start.elapsed().as_secs_f64() * 1000.0,
        arcs.len(),
        times.len()
    );

    // Path 5: 1-vs-N TCA screening
    let secondaries = synthetic_satellites(50, 12.0);
    let t_start = Instant::now();
    let hits = black_box(
        screen_tca_candidates_serial(
            &cluster[0],
            &secondaries,
            win_start,
            win_end,
            1.0e9,
            TcaFinderOptions::default(),
        )
        .expect("screen 1vN"),
    );
    println!(
        "path5_tca_screening: {:.3} ms (1 vs {}, {} hits)",
        t_start.elapsed().as_secs_f64() * 1000.0,
        secondaries.len(),
        hits.len()
    );
}
