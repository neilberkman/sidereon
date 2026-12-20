//! Exhaustive all-pairs verification of all-against-all catalog TCA screening.
//!
//! Compares [`screen_tca_catalog_serial`] and [`screen_tca_catalog_parallel`]
//! bit for bit against direct pairwise [`find_tca_candidates`] across every
//! unordered pair in hard ~1,000-satellite catalogs covering near-circular
//! single-height shells, highly elliptical orbits, geosynchronous and resonant
//! orbits, decaying objects (both inside and just outside the window),
//! co-orbiting and docked pairs, exact duplicates, and invalid element sets,
//! across multiple miss-distance thresholds.

use sidereon_core::astro::sgp4::{
    DecayLatch, DecayLatchedError, ElementSet, Error as Sgp4Error, JulianDate, Satellite,
};
use sidereon_core::astro::tca::{
    find_tca_candidates, screen_tca_catalog_parallel, screen_tca_catalog_serial, TcaCandidate,
    TcaCatalogEntry, TcaCatalogScreeningOptions, TcaCatalogScreeningReport, TcaError,
    TcaFinderOptions, TcaObject, TcaWindow,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

#[allow(clippy::too_many_arguments)]
fn make_elements(
    epoch: JulianDate,
    inclination_deg: f64,
    raan_deg: f64,
    eccentricity: f64,
    argp_deg: f64,
    mean_anomaly_deg: f64,
    mean_motion: f64,
    bstar: f64,
) -> ElementSet {
    ElementSet {
        epoch,
        bstar,
        mean_motion_dot: Some(0.0),
        mean_motion_double_dot: Some(0.0),
        eccentricity,
        argument_of_perigee_deg: argp_deg,
        inclination_deg,
        mean_anomaly_deg,
        mean_motion_rev_per_day: mean_motion,
        right_ascension_deg: raan_deg,
        catalog_number: None,
        omm_epoch_days: None,
    }
}

fn decaying_tle_elements(epoch_shift_days: f64) -> ElementSet {
    // High-drag low-perigee element set that decays ~3020 s after its epoch.
    let sat = Satellite::from_tle(
        "1 28872U 05037B   05333.02012661  .25992681  00000-0  24476-3 0  1534",
        "2 28872  96.4736 157.9986 0303955 244.0492 110.6523 16.46015938 10708",
    )
    .unwrap();
    let mut el = sat.elements().clone();
    el.epoch = JulianDate(el.epoch.0 + epoch_shift_days, el.epoch.1);
    el
}

/// Hard catalog 1 (1,004 entries): dense near-circular single-height LEO shell
/// plus co-orbiting, docked, duplicate, high-drag, decaying, eccentric-crossing,
/// and invalid element sets.
fn build_hard_shell_catalog(epoch: JulianDate, window_seconds: f64) -> Vec<TcaCatalogEntry> {
    let mut rng = SplitMix64::new(0x51de_2e01_cafe_0001);
    let mut entries = Vec::with_capacity(1_004);

    // 740 near-circular LEO satellites at one ~550 km height across crossing planes.
    let incls = [53.0, 53.2, 43.0, 70.0, 97.6];
    for k in 0..740usize {
        let inc = incls[k % incls.len()] + rng.range(-0.08, 0.08);
        let raan = rng.range(0.0, 360.0);
        let ecc = rng.range(0.00005, 0.0012);
        let argp = rng.range(0.0, 360.0);
        let ma = rng.range(0.0, 360.0);
        let n = 15.06 + rng.range(-0.003, 0.003);
        let bstar = rng.range(-2.0e-4, 8.0e-4);
        let ep = JulianDate(epoch.0, epoch.1 + rng.range(-0.5, 0.5));
        entries.push(TcaCatalogEntry::new(
            format!("SHELL-{k:04}"),
            make_elements(ep, inc, raan, ecc, argp, ma, n, bstar),
        ));
    }

    // 120 coplanar LEO satellites sharing one orbital plane at the same height.
    for k in 0..120usize {
        let ma = (k as f64 * 3.0 + rng.range(-0.15, 0.15)).rem_euclid(360.0);
        let n = 15.06 + rng.range(-0.001, 0.001);
        entries.push(TcaCatalogEntry::new(
            format!("COPLANAR-{k:03}"),
            make_elements(epoch, 53.2, 120.0, 0.00025, 90.0, ma, n, 2.0e-4),
        ));
    }

    // 40 co-orbiting and docked objects (20 close pairs).
    for k in 0..20usize {
        let raan = (k as f64 * 18.0) % 360.0;
        let ma = (k as f64 * 23.0) % 360.0;
        let base = make_elements(epoch, 51.64, raan, 0.00035, 260.0, ma, 15.54, 3.0e-4);
        let mut deputy = base.clone();
        if k < 10 {
            // Docked / very tight formation (< 0.5 km).
            deputy.mean_anomaly_deg = (ma + 0.0005).rem_euclid(360.0);
            deputy.mean_motion_rev_per_day += 1.0e-5;
        } else {
            // Co-orbiting overtaking chaser.
            deputy.mean_anomaly_deg = (ma - 0.8).rem_euclid(360.0);
            deputy.mean_motion_rev_per_day += 0.06;
        }
        entries.push(TcaCatalogEntry::new(format!("CHIEF-{k:02}"), base));
        entries.push(TcaCatalogEntry::new(format!("DEPUTY-{k:02}"), deputy));
    }

    // 30 exact duplicates (10 triplets across LEO, MEO, GEO).
    for k in 0..10usize {
        let (inc, ecc, n) = match k % 3 {
            0 => (53.2, 0.0002, 15.06),
            1 => (55.0, 0.01, 2.0056),
            _ => (0.05, 0.0001, 1.0027),
        };
        let dup = make_elements(
            epoch,
            inc,
            (k as f64 * 36.0) % 360.0,
            ecc,
            90.0,
            (k as f64 * 41.0) % 360.0,
            n,
            1.0e-4,
        );
        for copy in 0..3 {
            entries.push(TcaCatalogEntry::new(
                format!("DUP-{k:02}-{copy}"),
                dup.clone(),
            ));
        }
    }

    // 30 high-drag satellites (both negative and positive bstar).
    for k in 0..30usize {
        let bstar = if k % 2 == 0 {
            rng.range(-2.5, -0.05)
        } else {
            rng.range(0.005, 0.05)
        };
        let n = if bstar < 0.0 { 13.50 } else { 15.10 };
        entries.push(TcaCatalogEntry::new(
            format!("DRAG-{k:02}"),
            make_elements(
                epoch,
                89.0,
                rng.range(0.0, 360.0),
                rng.range(0.0002, 0.003),
                rng.range(0.0, 360.0),
                rng.range(0.0, 360.0),
                n,
                bstar,
            ),
        ));
    }

    // 20 eccentric orbits whose perigee passes through the 550 km shell.
    for k in 0..20usize {
        let ecc = rng.range(0.08, 0.70);
        let rp_km = 6_928.0 + rng.range(-25.0, 25.0);
        let a_km = rp_km / (1.0 - ecc);
        let mu = 398_600.8_f64;
        let n = (mu / (a_km * a_km * a_km)).sqrt() * 86_400.0 / core::f64::consts::TAU;
        entries.push(TcaCatalogEntry::new(
            format!("ECC-CROSS-{k:02}"),
            make_elements(
                epoch,
                rng.range(20.0, 95.0),
                rng.range(0.0, 360.0),
                ecc,
                rng.range(0.0, 360.0),
                rng.range(0.0, 360.0),
                n,
                0.0,
            ),
        ));
    }

    // 20 decaying satellites: 10 decay inside the window, 10 decay shortly after window_end.
    let base_dec = decaying_tle_elements(0.0);
    let base_shift_to_epoch = (epoch.0 - base_dec.epoch.0) + (epoch.1 - base_dec.epoch.1);
    for k in 0..10usize {
        // Epoch placed so decay (~3020 s after epoch) occurs inside [0, window_seconds].
        let lead_s = (3_020.0 - 0.5 * window_seconds).max(0.0) + k as f64 * 15.0;
        let mut el = decaying_tle_elements(base_shift_to_epoch - lead_s / 86_400.0);
        el.right_ascension_deg = (el.right_ascension_deg + k as f64 * 10.0) % 360.0;
        entries.push(TcaCatalogEntry::new(format!("DECAY-IN-{k:02}"), el));
    }
    for k in 0..10usize {
        // Decay occurs ~100..400 s AFTER window_end, so valid inside window.
        let tail_s = window_seconds - 2_900.0 + k as f64 * 30.0;
        let mut el = decaying_tle_elements(base_shift_to_epoch + tail_s / 86_400.0);
        el.right_ascension_deg = (el.right_ascension_deg + k as f64 * 12.0) % 360.0;
        entries.push(TcaCatalogEntry::new(format!("DECAY-AFTER-{k:02}"), el));
    }

    // 4 invalid element sets refused by SGP4.
    let mut bad1 = make_elements(epoch, 53.0, 0.0, 1.05, 0.0, 0.0, 15.0, 0.0);
    bad1.eccentricity = 1.05;
    let bad2 = make_elements(epoch, 53.0, 0.0, 0.001, 0.0, 0.0, 0.0, 0.0);
    let bad3 = make_elements(epoch, 53.0, 0.0, 0.001, 0.0, 0.0, -1.5, 0.0);
    let bad4 = make_elements(epoch, f64::NAN, 0.0, 0.001, 0.0, 0.0, 15.0, 0.0);
    entries.push(TcaCatalogEntry::new("INVALID-ECC", bad1));
    entries.push(TcaCatalogEntry::new("INVALID-ZERO-N", bad2));
    entries.push(TcaCatalogEntry::new("INVALID-NEG-N", bad3));
    entries.push(TcaCatalogEntry::new("INVALID-NAN-INC", bad4));

    assert_eq!(entries.len(), 1_004);
    entries
}

/// Hard catalog 2 (1,004 entries): multi-regime stress mix covering low
/// circular shells, highly elliptical (Molniya / GTO / THEMIS / MMS / extreme),
/// geosynchronous (equatorial Lyddane, inclined Lyddane, boundary-crossing,
/// direct IGSO), 12 h & 24 h resonant, high-drag, decaying, co-orbiting and
/// docked formations, exact duplicates, retrograde, and invalid inputs.
fn build_hard_multiregime_catalog(epoch: JulianDate, window_seconds: f64) -> Vec<TcaCatalogEntry> {
    let mut rng = SplitMix64::new(0x51de_2e02_beef_0002);
    let mut entries = Vec::with_capacity(1_004);

    // 220 near-circular LEO at one ISS-like height (~420 km) across equatorial, polar, ISS, retrograde.
    let leo_incls = [0.1, 51.64, 90.0, 97.4, 142.0];
    for k in 0..220usize {
        let inc = leo_incls[k % leo_incls.len()] + rng.range(-0.05, 0.05);
        entries.push(TcaCatalogEntry::new(
            format!("LEO-{k:03}"),
            make_elements(
                epoch,
                inc.clamp(0.01, 179.0),
                rng.range(0.0, 360.0),
                rng.range(0.00005, 0.0015),
                rng.range(0.0, 360.0),
                rng.range(0.0, 360.0),
                15.54 + rng.range(-0.005, 0.005),
                rng.range(-5.0e-4, 8.0e-4),
            ),
        ));
    }

    // 180 highly elliptical orbits (Molniya 12h resonant, GTO, THEMIS Lyddane, MMS, extreme unbounded).
    for k in 0..180usize {
        let (inc, ecc, n) = match k % 5 {
            0 => (
                63.4 + rng.range(-0.3, 0.3),
                rng.range(0.70, 0.76),
                2.006 + rng.range(-0.005, 0.005),
            ),
            1 => (
                rng.range(5.0, 28.0),
                rng.range(0.65, 0.74),
                rng.range(2.15, 2.35),
            ),
            2 => (
                rng.range(7.0, 10.5),
                rng.range(0.78, 0.84),
                0.878 + rng.range(-0.01, 0.01),
            ),
            3 => (
                rng.range(60.0, 75.0),
                rng.range(0.78, 0.83),
                rng.range(0.28, 0.50),
            ),
            _ => {
                if k < 175 {
                    (
                        rng.range(25.0, 85.0),
                        rng.range(0.35, 0.65),
                        rng.range(1.2, 4.5),
                    )
                } else {
                    // Unbounded extreme eccentricity (`el >= 0.95`).
                    (63.4, 0.96, 0.25)
                }
            }
        };
        entries.push(TcaCatalogEntry::new(
            format!("HEO-{k:03}"),
            make_elements(
                epoch,
                inc,
                rng.range(0.0, 360.0),
                ecc,
                rng.range(0.0, 360.0),
                rng.range(0.0, 360.0),
                n,
                0.0,
            ),
        ));
    }

    // 200 geosynchronous & 24h resonant (`irez == 1`): equatorial Lyddane, inclined Lyddane,
    // Lyddane-boundary (~11.46°), and direct IGSO.
    for k in 0..200usize {
        let inc = if k < 80 {
            rng.range(0.001, 0.5)
        } else if k < 140 {
            rng.range(1.5, 11.0)
        } else if k < 150 {
            11.459 + rng.range(-0.015, 0.015)
        } else {
            rng.range(12.5, 55.0)
        };
        entries.push(TcaCatalogEntry::new(
            format!("GEO-{k:03}"),
            make_elements(
                epoch,
                inc,
                rng.range(0.0, 360.0),
                rng.range(0.00002, 0.004),
                rng.range(0.0, 360.0),
                rng.range(0.0, 360.0),
                1.0027 + rng.range(-0.003, 0.003),
                0.0,
            ),
        ));
    }

    // 120 12h resonant (`irez == 2`) & MEO GNSS-like orbits.
    for k in 0..120usize {
        let (inc, ecc, n) = if k < 60 {
            (
                63.4 + rng.range(-1.0, 1.0),
                rng.range(0.52, 0.75),
                2.006 + rng.range(-0.02, 0.02),
            )
        } else {
            (
                55.0 + rng.range(-0.5, 0.5),
                rng.range(0.001, 0.02),
                2.0056 + rng.range(-0.005, 0.005),
            )
        };
        entries.push(TcaCatalogEntry::new(
            format!("MEO-RES-{k:03}"),
            make_elements(
                epoch,
                inc,
                rng.range(0.0, 360.0),
                ecc,
                rng.range(0.0, 360.0),
                rng.range(0.0, 360.0),
                n,
                0.0,
            ),
        ));
    }

    // 120 high-drag, low-perigee (`isimp = 1`), and decaying orbits.
    let base_dec = decaying_tle_elements(0.0);
    let base_shift_to_epoch = (epoch.0 - base_dec.epoch.0) + (epoch.1 - base_dec.epoch.1);
    for k in 0..96usize {
        let bstar = if k % 3 == 0 {
            rng.range(-3.5, -0.05)
        } else {
            rng.range(0.001, 0.06)
        };
        let n = if bstar < 0.0 {
            rng.range(13.4, 13.8)
        } else {
            rng.range(15.2, 16.1)
        };
        entries.push(TcaCatalogEntry::new(
            format!("HDRAG-{k:02}"),
            make_elements(
                epoch,
                rng.range(45.0, 98.0),
                rng.range(0.0, 360.0),
                rng.range(0.0001, 0.004),
                rng.range(0.0, 360.0),
                rng.range(0.0, 360.0),
                n,
                bstar,
            ),
        ));
    }
    for k in 0..12usize {
        let lead_s = (3_020.0 - 0.5 * window_seconds).max(0.0) + k as f64 * 10.0;
        let mut el = decaying_tle_elements(base_shift_to_epoch - lead_s / 86_400.0);
        el.right_ascension_deg = (el.right_ascension_deg + k as f64 * 15.0) % 360.0;
        entries.push(TcaCatalogEntry::new(format!("MDECAY-IN-{k:02}"), el));
    }
    for k in 0..12usize {
        let tail_s = window_seconds - 2_900.0 + k as f64 * 25.0;
        let mut el = decaying_tle_elements(base_shift_to_epoch + tail_s / 86_400.0);
        el.right_ascension_deg = (el.right_ascension_deg + k as f64 * 15.0) % 360.0;
        entries.push(TcaCatalogEntry::new(format!("MDECAY-AFTER-{k:02}"), el));
    }

    // 80 co-orbiting and docked pairs across LEO, HEO, and GEO.
    for k in 0..40usize {
        let (inc, ecc, n) = match k % 4 {
            0 => (51.64, 0.0003, 15.54),
            1 => (59.86, 0.80, 1.2207),
            2 => (0.02, 0.0001, 1.0027),
            _ => (63.4, 0.74, 2.006),
        };
        let raan = (k as f64 * 9.0) % 360.0;
        let ma = (k as f64 * 17.0) % 360.0;
        let chief = make_elements(epoch, inc, raan, ecc, 200.0, ma, n, 0.0);
        let mut deputy = chief.clone();
        if k % 2 == 0 {
            deputy.mean_anomaly_deg = (ma + 0.001).rem_euclid(360.0);
            deputy.mean_motion_rev_per_day += 2.0e-5;
        } else {
            deputy.mean_anomaly_deg = (ma - 0.5).rem_euclid(360.0);
            deputy.mean_motion_rev_per_day += 0.03;
        }
        entries.push(TcaCatalogEntry::new(format!("FORM-A-{k:02}"), chief));
        entries.push(TcaCatalogEntry::new(format!("FORM-B-{k:02}"), deputy));
    }

    // 40 exact duplicates (20 pairs across regimes).
    for k in 0..20usize {
        let base = entries[k * 35].elements.clone();
        entries.push(TcaCatalogEntry::new(format!("MDUP-A-{k:02}"), base.clone()));
        entries.push(TcaCatalogEntry::new(format!("MDUP-B-{k:02}"), base));
    }

    // 40 retrograde / extreme inclination (including near-180° unbounded).
    for k in 0..40usize {
        let inc = if k < 36 {
            rng.range(120.0, 165.0)
        } else {
            179.9
        };
        entries.push(TcaCatalogEntry::new(
            format!("RETRO-{k:02}"),
            make_elements(
                epoch,
                inc,
                rng.range(0.0, 360.0),
                rng.range(0.0002, 0.01),
                rng.range(0.0, 360.0),
                rng.range(0.0, 360.0),
                14.5 + rng.range(-0.5, 0.5),
                1.0e-4,
            ),
        ));
    }

    // 4 invalid element sets.
    entries.push(TcaCatalogEntry::new(
        "MINVALID-1",
        make_elements(epoch, 51.6, 0.0, -0.01, 0.0, 0.0, 15.0, 0.0),
    ));
    entries.push(TcaCatalogEntry::new(
        "MINVALID-2",
        make_elements(epoch, 51.6, 0.0, 1.0, 0.0, 0.0, 15.0, 0.0),
    ));
    entries.push(TcaCatalogEntry::new(
        "MINVALID-3",
        make_elements(epoch, 51.6, 0.0, 0.001, 0.0, 0.0, f64::INFINITY, 0.0),
    ));
    entries.push(TcaCatalogEntry::new(
        "MINVALID-4",
        make_elements(epoch, 51.6, 0.0, 0.001, 0.0, 0.0, 15.0, f64::NAN),
    ));

    assert_eq!(entries.len(), 1_004);
    entries
}

/// Brute-force reference: runs `find_tca_candidates` on every unordered pair
/// among valid satellites using at most 3 worker threads.
fn brute_force_all_pairs(
    catalog: &[TcaCatalogEntry],
    window: TcaWindow,
    finder: TcaFinderOptions,
) -> (Vec<(usize, usize, TcaCandidate)>, Vec<usize>) {
    let mut valid: Vec<(usize, Satellite)> = Vec::with_capacity(catalog.len());
    let mut failed_indices: Vec<usize> = Vec::new();

    for (idx, entry) in catalog.iter().enumerate() {
        let Ok(sat) = Satellite::from_elements_with_opsmode(&entry.elements, entry.opsmode) else {
            failed_indices.push(idx);
            continue;
        };
        if sat
            .propagate_jd_with_decay_latch(window.start, &mut DecayLatch::new())
            .is_err()
            || sat
                .propagate_jd_with_decay_latch(window.end, &mut DecayLatch::new())
                .is_err()
        {
            failed_indices.push(idx);
            continue;
        }
        valid.push((idx, sat));
    }

    let n = valid.len();
    let threads = 3usize.min(n.max(1));
    type ThreadChunk = (Vec<(usize, usize, usize, TcaCandidate)>, Vec<usize>);
    let mut per_thread: Vec<ThreadChunk> = std::thread::scope(|s| {
        let valid_ref = &valid;
        let handles: Vec<_> = (0..threads)
            .map(|tid| {
                s.spawn(move || {
                    let mut hits = Vec::new();
                    let mut late_failed = Vec::new();
                    let mut a = tid;
                    while a < n {
                        let (orig_i, sat_i) = &valid_ref[a];
                        for b in (a + 1)..n {
                            let (orig_j, sat_j) = &valid_ref[b];
                            match find_tca_candidates(
                                sat_i,
                                sat_j,
                                window.start,
                                window.end,
                                finder,
                            ) {
                                Ok(cands) => {
                                    for (seq, cand) in cands.into_iter().enumerate() {
                                        hits.push((*orig_i, *orig_j, seq, cand));
                                    }
                                }
                                Err(TcaError::Propagate { object, .. }) => {
                                    let failed = match object {
                                        sidereon_core::astro::tca::TcaObject::Primary => *orig_i,
                                        sidereon_core::astro::tca::TcaObject::Secondary => *orig_j,
                                    };
                                    late_failed.push(failed);
                                }
                                Err(other) => panic!("unexpected TCA error: {other}"),
                            }
                        }
                        a += threads;
                    }
                    (hits, late_failed)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut all_hits = Vec::new();
    for (hits, late) in per_thread.drain(..) {
        all_hits.extend(hits);
        failed_indices.extend(late);
    }
    failed_indices.sort_unstable();
    failed_indices.dedup();

    if !failed_indices.is_empty() {
        all_hits.retain(|(i, j, _, _)| {
            failed_indices.binary_search(i).is_err() && failed_indices.binary_search(j).is_err()
        });
    }
    all_hits.sort_by_key(|(i, j, seq, _)| (*i, *j, *seq));
    let flat = all_hits
        .into_iter()
        .map(|(i, j, _, cand)| (i, j, cand))
        .collect();
    (flat, failed_indices)
}

fn assert_report_matches_brute_force(
    label: &str,
    catalog: &[TcaCatalogEntry],
    report: &TcaCatalogScreeningReport,
    brute_hits: &[(usize, usize, TcaCandidate)],
    brute_failed: &[usize],
    threshold: f64,
) {
    let report_failed: Vec<usize> = report.errors.iter().map(|e| e.index).collect();
    assert_eq!(
        report_failed, brute_failed,
        "{label} (D={threshold}): failed satellite indices differ"
    );
    for err in &report.errors {
        assert_eq!(err.name, catalog[err.index].name);
    }

    let expected: Vec<&(usize, usize, TcaCandidate)> = brute_hits
        .iter()
        .filter(|(_, _, c)| c.miss_distance_km <= threshold)
        .collect();

    assert_eq!(
        report.hits.len(),
        expected.len(),
        "{label} (D={threshold}): hit count mismatch (got {}, expected {})",
        report.hits.len(),
        expected.len()
    );

    for (actual, (ei, ej, ec)) in report.hits.iter().zip(expected) {
        assert_eq!(
            (actual.primary_index, actual.secondary_index),
            (*ei, *ej),
            "{label} (D={threshold}): pair index mismatch"
        );
        assert_eq!(actual.primary_name, catalog[*ei].name);
        assert_eq!(actual.secondary_name, catalog[*ej].name);
        let ac = &actual.candidate;
        assert_eq!(ac.tca_time.0.to_bits(), ec.tca_time.0.to_bits(), "{label}");
        assert_eq!(ac.tca_time.1.to_bits(), ec.tca_time.1.to_bits(), "{label}");
        assert_eq!(
            ac.tca_seconds_since_window_start.to_bits(),
            ec.tca_seconds_since_window_start.to_bits(),
            "{label}"
        );
        assert_eq!(
            ac.miss_distance_km.to_bits(),
            ec.miss_distance_km.to_bits(),
            "{label}"
        );
        for k in 0..3 {
            assert_eq!(
                ac.relative_position_km[k].to_bits(),
                ec.relative_position_km[k].to_bits(),
                "{label}"
            );
            assert_eq!(
                ac.relative_velocity_km_s[k].to_bits(),
                ec.relative_velocity_km_s[k].to_bits(),
                "{label}"
            );
        }
    }

    if report.stats.time_tiles == 1 {
        let s = report.stats;
        assert_eq!(
            s.discarded_radial
                + s.discarded_orbit_geometry
                + s.discarded_time_window
                + s.discarded_grid
                + s.searched_pairs,
            s.pairs_total,
            "{label}: single-tile stage counts must partition pairs_total"
        );
    }
}

fn verify_catalog_against_all_pairs(
    label: &str,
    catalog: &[TcaCatalogEntry],
    window: TcaWindow,
    thresholds: &[f64],
    options: TcaCatalogScreeningOptions,
) {
    let (brute_hits, brute_failed) = brute_force_all_pairs(catalog, window, options.finder);
    assert!(
        !brute_failed.is_empty(),
        "{label}: expected decaying/invalid satellites in test catalog"
    );

    for &threshold in thresholds {
        let serial = screen_tca_catalog_serial(catalog, window, threshold, options).unwrap();
        let parallel = screen_tca_catalog_parallel(catalog, window, threshold, options).unwrap();
        assert_eq!(
            serial, parallel,
            "{label} (D={threshold}): parallel must equal serial bit for bit"
        );
        assert_report_matches_brute_force(
            label,
            catalog,
            &serial,
            &brute_hits,
            &brute_failed,
            threshold,
        );
    }
}

#[test]
fn hard_1000_shell_catalog_matches_all_pairs_bit_for_bit() {
    let epoch = JulianDate(2_461_016.5, 0.0);
    let span_s = 1_800.0;
    let window = TcaWindow::from_start_and_duration_seconds(epoch, span_s).unwrap();
    let catalog = build_hard_shell_catalog(epoch, span_s);
    verify_catalog_against_all_pairs(
        "hard_1000_shell",
        &catalog,
        window,
        &[0.0, 2.0, 25.0, 150.0],
        TcaCatalogScreeningOptions::default(),
    );
}

#[test]
fn hard_1000_multiregime_catalog_matches_all_pairs_bit_for_bit() {
    let epoch = JulianDate(2_461_016.5, 0.0);
    let span_s = 1_800.0;
    let window = TcaWindow::from_start_and_duration_seconds(epoch, span_s).unwrap();
    let catalog = build_hard_multiregime_catalog(epoch, span_s);
    verify_catalog_against_all_pairs(
        "hard_1000_multiregime",
        &catalog,
        window,
        &[0.0, 5.0, 50.0, 250.0],
        TcaCatalogScreeningOptions::default(),
    );
}

#[test]
fn hard_24h_multiregime_catalog_matches_all_pairs_bit_for_bit_including_tiling_and_fixed_step() {
    let epoch = JulianDate(2_461_016.5, 0.0);
    let span_s = 86_400.0;
    let window = TcaWindow::from_start_and_duration_seconds(epoch, span_s).unwrap();

    // Select a 120-satellite slice spanning every regime of the multi-regime catalog.
    let full = build_hard_multiregime_catalog(epoch, span_s);
    let mut slice = Vec::with_capacity(120);
    for idx in (0..full.len()).step_by(9) {
        slice.push(full[idx].clone());
    }
    // Always include the decaying-in-window, decaying-after-window, unbounded, and invalid entries.
    for entry in &full {
        let must_include = entry.name.starts_with("MDECAY-IN-00")
            || entry.name.starts_with("MDECAY-AFTER-00")
            || entry.name.starts_with("INVALID")
            || entry.name.starts_with("MINVALID")
            || entry.name.starts_with("FORM-A-00")
            || entry.name.starts_with("FORM-B-00")
            || entry.name.starts_with("MDUP-A-00")
            || entry.name.starts_with("MDUP-B-00");
        if must_include && !slice.iter().any(|e| e.name == entry.name) {
            slice.push(entry.clone());
        }
    }

    // 1. Default Skyfield search, single tile, multiple thresholds.
    verify_catalog_against_all_pairs(
        "hard_24h_skyfield",
        &slice,
        window,
        &[0.0, 10.0, 100.0, 500.0],
        TcaCatalogScreeningOptions::default(),
    );

    // 2. Tiny memory budget forcing time tiling (`time_tiles > 4`).
    let tiled_opts = TcaCatalogScreeningOptions::default().with_max_grid_memory_bytes(64 * 1024);
    let single =
        screen_tca_catalog_serial(&slice, window, 100.0, TcaCatalogScreeningOptions::default())
            .unwrap();
    let tiled_s = screen_tca_catalog_serial(&slice, window, 100.0, tiled_opts).unwrap();
    let tiled_p = screen_tca_catalog_parallel(&slice, window, 100.0, tiled_opts).unwrap();
    assert!(tiled_s.stats.time_tiles > 4);
    assert_eq!(tiled_s, tiled_p);
    assert_eq!(tiled_s.hits, single.hits);
    assert_eq!(tiled_s.errors, single.errors);

    // 3. Explicit fixed-step `TcaFinderOptions`.
    let mut fixed = TcaFinderOptions::default();
    fixed.coarse_step_seconds = 120.0;
    fixed.time_tolerance_seconds = 0.01;
    verify_catalog_against_all_pairs(
        "hard_24h_fixed_step",
        &slice,
        window,
        &[25.0, 200.0],
        TcaCatalogScreeningOptions::default().with_finder(fixed),
    );
}

#[test]
#[ignore = "full 24-hour brute-force comparison over two 1,004-satellite catalogs (~977,000 pairs); run in release mode"]
fn hard_1000_catalogs_full_24h_matches_all_pairs_bit_for_bit() {
    let epoch = JulianDate(2_461_016.5, 0.0);
    let span_s = 86_400.0;
    let window = TcaWindow::from_start_and_duration_seconds(epoch, span_s).unwrap();

    let shell = build_hard_shell_catalog(epoch, span_s);
    verify_catalog_against_all_pairs(
        "hard_1000_shell_24h",
        &shell,
        window,
        &[0.0, 2.0, 20.0, 100.0],
        TcaCatalogScreeningOptions::default(),
    );

    let multi = build_hard_multiregime_catalog(epoch, span_s);
    verify_catalog_against_all_pairs(
        "hard_1000_multiregime_24h",
        &multi,
        window,
        &[0.0, 5.0, 50.0, 200.0],
        TcaCatalogScreeningOptions::default(),
    );
}

#[cfg(sidereon_repo_tests)]
#[test]
fn stations_catalog_matches_pinned_skyfield_1_54_fixture_bit_for_bit() {
    use serde_json::Value;
    use sidereon_core::astro::sgp4::parse_tle_file;

    let doc: Value = serde_json::from_str(include_str!("fixtures/skyfield_catalog_tca.json"))
        .expect("parse skyfield_catalog_tca.json");
    assert_eq!(doc["skyfield"], "1.54");
    assert_eq!(doc["sgp4"], "2.22");

    let bits = |v: &Value| u64::from_str_radix(v.as_str().unwrap(), 16).unwrap();
    let parse_jd = |v: &Value| JulianDate(f64::from_bits(bits(&v[0])), f64::from_bits(bits(&v[1])));

    let tle_file = parse_tle_file(include_str!("fixtures/celestrak/stations.tle"));
    assert_eq!(tle_file.skipped(), 0);
    let catalog: Vec<TcaCatalogEntry> = tle_file
        .satellites
        .iter()
        .map(TcaCatalogEntry::from_named_satellite)
        .collect();

    let window = TcaWindow::new(parse_jd(&doc["start"]), parse_jd(&doc["end"]));
    let threshold = doc["threshold_km"].as_f64().unwrap();

    let serial = screen_tca_catalog_serial(
        &catalog,
        window,
        threshold,
        TcaCatalogScreeningOptions::default(),
    )
    .unwrap();
    let parallel = screen_tca_catalog_parallel(
        &catalog,
        window,
        threshold,
        TcaCatalogScreeningOptions::default(),
    )
    .unwrap();
    assert_eq!(serial, parallel);
    assert!(serial.errors.is_empty());

    let expected_hits = doc["hits"].as_array().unwrap();
    assert_eq!(serial.hits.len(), expected_hits.len());
    assert!(!expected_hits.is_empty());

    for (actual, expected) in serial.hits.iter().zip(expected_hits) {
        assert_eq!(
            actual.primary_index,
            expected["primary_index"].as_u64().unwrap() as usize
        );
        assert_eq!(
            actual.secondary_index,
            expected["secondary_index"].as_u64().unwrap() as usize
        );
        assert_eq!(
            actual.primary_name,
            expected["primary_name"].as_str().unwrap()
        );
        assert_eq!(
            actual.secondary_name,
            expected["secondary_name"].as_str().unwrap()
        );
        let c = actual.candidate;
        assert_eq!(c.tca_time.0.to_bits(), bits(&expected["jd"][0]));
        assert_eq!(c.tca_time.1.to_bits(), bits(&expected["jd"][1]));
        assert_eq!(
            c.tca_seconds_since_window_start.to_bits(),
            bits(&expected["seconds"])
        );
        assert_eq!(c.miss_distance_km.to_bits(), bits(&expected["km"]));
        for k in 0..3 {
            assert_eq!(
                c.relative_position_km[k].to_bits(),
                bits(&expected["position"][k])
            );
            assert_eq!(
                c.relative_velocity_km_s[k].to_bits(),
                bits(&expected["velocity"][k])
            );
        }
    }
}

fn add_seconds_jd(jd: JulianDate, seconds: f64) -> JulianDate {
    JulianDate(jd.0, jd.1 + seconds / 86_400.0)
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm3([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

fn find_normal_rebound_jd(sat: &Satellite, direction: f64) -> JulianDate {
    let epoch = sat.epoch_jd();
    let mut t_prev = 0.0_f64;
    let mut t_cur = 60.0 * direction;
    let mut bracket = None;
    for _ in 0..160 {
        let jd = add_seconds_jd(epoch, t_cur * 60.0);
        let decayed = matches!(
            sat.propagate_jd_with_decay_latch(jd, &mut DecayLatch::new()),
            Err(DecayLatchedError::Decayed { .. })
        );
        if decayed {
            if let Ok(pred) = sat.propagate_jd(jd) {
                let r = norm3(pred.position);
                if r >= 8_500.0 && r.is_finite() {
                    bracket = Some((t_prev, t_cur));
                    break;
                }
            }
        }
        t_prev = t_cur;
        t_cur *= 1.15;
    }
    let (mut lo, mut hi) = bracket.expect("satellite must rebound past decay in plain SGP4");
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        let jd = add_seconds_jd(epoch, mid * 60.0);
        let decayed = matches!(
            sat.propagate_jd_with_decay_latch(jd, &mut DecayLatch::new()),
            Err(DecayLatchedError::Decayed { .. })
        );
        let above = decayed
            && sat
                .propagate_jd(jd)
                .is_ok_and(|p| norm3(p.position) >= 8_500.0);
        if above {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    add_seconds_jd(epoch, hi * 60.0)
}

fn make_circular_partner_at_position(epoch: JulianDate, target_pos: [f64; 3]) -> ElementSet {
    let mu = 398_600.8_f64;
    let r_target = norm3(target_pos);
    let phi_target = libm::atan2(target_pos[2], libm::hypot(target_pos[0], target_pos[1]));
    let lam_target = libm::atan2(target_pos[1], target_pos[0]);
    let inc_rad = (phi_target.abs() + 0.25).min(0.5 * core::f64::consts::PI);
    let sin_inc = libm::sin(inc_rad);
    let cos_inc = libm::cos(inc_rad);
    let u_target = libm::asin((target_pos[2] / (r_target * sin_inc)).clamp(-1.0, 1.0));
    let alpha_target = libm::atan2(libm::sin(u_target) * cos_inc, libm::cos(u_target));

    let mut a_km = r_target;
    let mut u_cur = u_target;
    let mut raan_cur = lam_target - alpha_target;
    let mut best = make_elements(epoch, 51.6, 0.0, 0.0001, 0.0, 0.0, 15.0, 0.0);
    for _ in 0..8 {
        let n = (mu / (a_km * a_km * a_km)).sqrt() * 86_400.0 / core::f64::consts::TAU;
        let el = make_elements(
            epoch,
            inc_rad.to_degrees(),
            raan_cur.to_degrees().rem_euclid(360.0),
            0.0001,
            0.0,
            u_cur.to_degrees().rem_euclid(360.0),
            n,
            0.0,
        );
        let q = Satellite::from_elements(&el)
            .unwrap()
            .propagate_jd(epoch)
            .unwrap()
            .position;
        best = el;
        let r_q = norm3(q);
        let u_q = libm::asin((q[2] / (r_q * sin_inc)).clamp(-1.0, 1.0));
        let lam_q = libm::atan2(q[1], q[0]);
        a_km *= r_target / r_q;
        u_cur += u_target - u_q;
        raan_cur += ((lam_target - lam_q) + core::f64::consts::PI)
            .rem_euclid(core::f64::consts::TAU)
            - core::f64::consts::PI;
    }
    best
}

#[test]
fn post_decay_rebound_matches_pairwise_search_across_branches_and_directions() {
    // Full drag branch (isimp = 0, perigee ~284 km): SATCAT 55897.
    let sat_full = Satellite::from_tle(
        "1 55897U 22151AAV 25058.12407234  .09435527  24934+0  44853-1 0  9999",
        "2 55897  98.5849 110.9278 0014449 269.2407  90.7207 15.92146194 26688",
    )
    .unwrap();
    let base_epoch = sat_full.epoch_jd();

    // Simplified drag branch (isimp = 1, perigee < 220 km), positive and negative B*.
    // Inclination 60 deg (con41 < 0) with small eccentricity keeps `em` inside
    // (0, 1) past `tempa = 0`, so plain SGP4 rebounds cleanly to `Ok`.
    let simp_pos_el = make_elements(base_epoch, 60.0, 20.0, 0.0001, 90.0, 15.0, 16.3, 0.05);
    let mut simp_neg_el = simp_pos_el.clone();
    simp_neg_el.bstar = -0.05;

    let cases = [
        ("REBOUND_FULL_FWD", sat_full.elements().clone(), 1.0_f64),
        ("REBOUND_FULL_BWD", sat_full.elements().clone(), -1.0_f64),
        ("REBOUND_SIMP_FWD", simp_pos_el.clone(), 1.0_f64),
        ("REBOUND_SIMP_BWD", simp_neg_el.clone(), -1.0_f64),
    ];

    for (name, decayed_el, direction) in cases {
        let decayed_sat = Satellite::from_elements(&decayed_el).unwrap();
        let t_mid = find_normal_rebound_jd(&decayed_sat, direction);
        let win_start = add_seconds_jd(t_mid, -600.0);
        let win_end = add_seconds_jd(t_mid, 600.0);
        let window = TcaWindow::new(win_start, win_end);

        // Plain SGP4 returns a normal Earth-orbit position across the whole window,
        // while a fresh decay latch reports Decayed.
        for k in 0..=20usize {
            let jd = add_seconds_jd(win_start, k as f64 * 60.0);
            let raw = decayed_sat.propagate_jd(jd).expect(name);
            let r = norm3(raw.position);
            assert!(
                (6_800.0..=16_000.0).contains(&r),
                "{name}: expected normal rebound radius, got {r} km"
            );
            assert!(
                matches!(
                    decayed_sat.propagate_jd_with_decay_latch(jd, &mut DecayLatch::new()),
                    Err(DecayLatchedError::Decayed { .. })
                ),
                "{name}: fresh latch must report Decayed"
            );
        }

        // Place a healthy partner directly on the false rebound trajectory at `t_mid`.
        let false_pos = decayed_sat.propagate_jd(t_mid).unwrap().position;
        let partner_el = make_circular_partner_at_position(t_mid, false_pos);
        let partner_sat = Satellite::from_elements(&partner_el).unwrap();
        let false_sep = dist3(false_pos, partner_sat.propagate_jd(t_mid).unwrap().position);
        assert!(
            false_sep < 1.0,
            "{name}: partner must sit within 1 km of false rebound position (got {false_sep} km)"
        );

        // Pairwise search refuses the decayed satellite in both orders.
        assert_eq!(
            find_tca_candidates(
                &decayed_sat,
                &partner_sat,
                window.start,
                window.end,
                TcaFinderOptions::default(),
            ),
            Err(TcaError::Propagate {
                object: TcaObject::Primary,
                source: Sgp4Error::Sgp4 { code: 6 },
            }),
            "{name}: pairwise primary"
        );
        assert_eq!(
            find_tca_candidates(
                &partner_sat,
                &decayed_sat,
                window.start,
                window.end,
                TcaFinderOptions::default(),
            ),
            Err(TcaError::Propagate {
                object: TcaObject::Secondary,
                source: Sgp4Error::Sgp4 { code: 6 },
            }),
            "{name}: pairwise secondary"
        );

        // Healthy background pair with a real close approach inside `window`, plus a disjoint GEO.
        let healthy_a = make_elements(t_mid, 51.64, 100.0, 0.0003, 90.0, 45.0, 15.54, 1.0e-4);
        let healthy_b = make_elements(t_mid, 51.64, 100.0, 0.0003, 90.0, 45.01, 15.545, 1.0e-4);
        let geo = make_elements(t_mid, 0.05, 45.0, 0.0002, 0.0, 120.0, 1.0027, 0.0);

        let clean_cat = [
            TcaCatalogEntry::new("FALSE_PARTNER", partner_el.clone()),
            TcaCatalogEntry::new("HEALTHY_A", healthy_a.clone()),
            TcaCatalogEntry::new("HEALTHY_B", healthy_b.clone()),
            TcaCatalogEntry::new("GEO", geo.clone()),
        ];
        let clean = screen_tca_catalog_serial(
            &clean_cat,
            window,
            25.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert!(clean.errors.is_empty(), "{name}: clean catalog errors");
        assert!(!clean.hits.is_empty(), "{name}: clean catalog must hit");

        let mixed_cat = [
            TcaCatalogEntry::new(name, decayed_el.clone()),
            TcaCatalogEntry::new("FALSE_PARTNER", partner_el.clone()),
            TcaCatalogEntry::new("HEALTHY_A", healthy_a),
            TcaCatalogEntry::new("HEALTHY_B", healthy_b),
            TcaCatalogEntry::new("GEO", geo),
        ];
        let serial = screen_tca_catalog_serial(
            &mixed_cat,
            window,
            25.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        let parallel = screen_tca_catalog_parallel(
            &mixed_cat,
            window,
            25.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert_eq!(serial, parallel, "{name}: serial vs parallel");
        assert_eq!(serial.errors.len(), 1, "{name}: error count");
        assert_eq!(serial.errors[0].index, 0);
        assert_eq!(serial.errors[0].name, name);
        assert_eq!(serial.errors[0].error, Sgp4Error::Sgp4 { code: 6 });

        // No hit may mention the decayed satellite, and the rest of the catalog is bit-identical.
        assert!(serial
            .hits
            .iter()
            .all(|h| h.primary_index != 0 && h.secondary_index != 0));
        assert_eq!(serial.hits.len(), clean.hits.len(), "{name}: hit count");
        for (got, exp) in serial.hits.iter().zip(&clean.hits) {
            assert_eq!(got.primary_index, exp.primary_index + 1);
            assert_eq!(got.secondary_index, exp.secondary_index + 1);
            assert_eq!(got.primary_name, exp.primary_name);
            assert_eq!(got.secondary_name, exp.secondary_name);
            assert_eq!(got.candidate, exp.candidate);
        }

        // Agree with all-pairs brute force on the mixed catalog.
        let (brute_hits, brute_failed) =
            brute_force_all_pairs(&mixed_cat, window, TcaFinderOptions::default());
        assert_report_matches_brute_force(
            name,
            &mixed_cat,
            &serial,
            &brute_hits,
            &brute_failed,
            25.0,
        );

        // Two decayed satellites screened together (no healthy partner) must both be reported.
        let mut second_decayed = decayed_el;
        second_decayed.right_ascension_deg = (second_decayed.right_ascension_deg + 15.0) % 360.0;
        let two_decayed = [
            TcaCatalogEntry::new(format!("{name}_A"), decayed_sat.elements().clone()),
            TcaCatalogEntry::new(format!("{name}_B"), second_decayed),
        ];
        let rep_two_s = screen_tca_catalog_serial(
            &two_decayed,
            window,
            25.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        let rep_two_p = screen_tca_catalog_parallel(
            &two_decayed,
            window,
            25.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert_eq!(rep_two_s, rep_two_p, "{name}: two-decayed serial/parallel");
        assert!(rep_two_s.hits.is_empty());
        assert_eq!(rep_two_s.errors.len(), 2, "{name}: both decayed reported");
        assert_eq!(rep_two_s.errors[0].name, format!("{name}_A"));
        assert_eq!(rep_two_s.errors[1].name, format!("{name}_B"));
        assert_eq!(rep_two_s.errors[0].error, Sgp4Error::Sgp4 { code: 6 });
        assert_eq!(rep_two_s.errors[1].error, Sgp4Error::Sgp4 { code: 6 });
    }

    // Window spanning from valid epoch (`t = 0`) through decay into rebound where
    // plain SGP4 returns `Ok` at both endpoints.
    let fwd_rebound_end = find_normal_rebound_jd(&sat_full, 1.0);
    let span_window = TcaWindow::new(base_epoch, fwd_rebound_end);
    assert!(sat_full.propagate_jd(span_window.start).is_ok());
    assert!(sat_full.propagate_jd(span_window.end).is_ok());
    let span_partner = make_circular_partner_at_position(
        fwd_rebound_end,
        sat_full.propagate_jd(fwd_rebound_end).unwrap().position,
    );
    let span_cat = [
        TcaCatalogEntry::new("DECAY_SPAN", sat_full.elements().clone()),
        TcaCatalogEntry::new("SPAN_PARTNER", span_partner),
    ];
    let span_s = screen_tca_catalog_serial(
        &span_cat,
        span_window,
        50.0,
        TcaCatalogScreeningOptions::default(),
    )
    .unwrap();
    let span_p = screen_tca_catalog_parallel(
        &span_cat,
        span_window,
        50.0,
        TcaCatalogScreeningOptions::default(),
    )
    .unwrap();
    assert_eq!(span_s, span_p);
    assert!(span_s.hits.is_empty());
    assert_eq!(span_s.errors.len(), 1);
    assert_eq!(span_s.errors[0].name, "DECAY_SPAN");
    assert_eq!(span_s.errors[0].error, Sgp4Error::Sgp4 { code: 6 });

    // Polar near-circular orbit with `am < 1.0` whose J2 short-period uplift keeps
    // `mrt > 1.0` everywhere: plain SGP4 succeeds across the window, yet both
    // pairwise search and catalog screening must reject it even against a disjoint GEO.
    let epoch = JulianDate(2_461_016.5, 0.0);
    let polar_window = TcaWindow::from_start_and_duration_seconds(epoch, 3_600.0).unwrap();
    let polar_el = make_elements(epoch, 90.0, 30.0, 0.00117, 270.0, 0.0, 17.038, 0.0);
    let polar_sat = Satellite::from_elements(&polar_el).unwrap();
    assert!(polar_sat.propagate_jd(polar_window.start).is_ok());
    assert!(polar_sat.propagate_jd(polar_window.end).is_ok());
    let geo_el = make_elements(epoch, 0.05, 45.0, 0.0002, 0.0, 120.0, 1.0027, 0.0);
    let geo_sat = Satellite::from_elements(&geo_el).unwrap();
    assert_eq!(
        find_tca_candidates(
            &polar_sat,
            &geo_sat,
            polar_window.start,
            polar_window.end,
            TcaFinderOptions::default(),
        ),
        Err(TcaError::Propagate {
            object: TcaObject::Primary,
            source: Sgp4Error::Sgp4 { code: 6 },
        })
    );
    let polar_cat = [
        TcaCatalogEntry::new("POLAR_AM_DECAY", polar_el),
        TcaCatalogEntry::new("DISJOINT_GEO", geo_el),
    ];
    let polar_s = screen_tca_catalog_serial(
        &polar_cat,
        polar_window,
        50.0,
        TcaCatalogScreeningOptions::default(),
    )
    .unwrap();
    let polar_p = screen_tca_catalog_parallel(
        &polar_cat,
        polar_window,
        50.0,
        TcaCatalogScreeningOptions::default(),
    )
    .unwrap();
    assert_eq!(polar_s, polar_p);
    assert!(polar_s.hits.is_empty());
    assert_eq!(polar_s.errors.len(), 1);
    assert_eq!(polar_s.errors[0].name, "POLAR_AM_DECAY");
    assert_eq!(polar_s.errors[0].error, Sgp4Error::Sgp4 { code: 6 });
}
