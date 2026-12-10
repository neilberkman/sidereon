//! SSR-corrected satellite states against RTKLIB demo5 `satposs` with `EPHOPT_SSRAPC`.
//!
//! `tests/fixtures/ssr/rtklib_satpos_ssr_oracle.json` is written by
//! `fixtures-generators/rtklib_ssr_oracle/generate.sh` (RTKLIB demo5 75a2e562,
//! `-ffp-contract=off`, portable libm). RTKLIB decodes each SSR stream with `decode_rtcm3`,
//! copies the decoded corrections into `nav.ssr` at the end of each SSR epoch, places a
//! pseudorange per corrected satellite at observation epochs after it and evaluates
//! `satposs`. Each case gives the transmission epoch `satposs` forms (whole J2000 second
//! and binary64 fraction), the corrections in `nav.ssr` and the position, velocity and
//! clock `satpos_ssr` returns, or none.
//!
//! The streams:
//! - `SSRA03IGS0_2026188140760_3epoch.rtcm3`, real GPS, GLONASS, Galileo and BeiDou
//!   corrections over three and four SSR epochs, with
//!   `BRDC00WRD_S_20261880000_01D_MN_SSR_20261881400.rnx`. That file leaves out the
//!   records the corrections of E09, E25 and R24 name, so those satellites' corrections
//!   name an issue the receiver does not hold. Observation epochs reach 100 s past the
//!   last SSR epoch, past RTKLIB's 90 s `MAXAGESSR`.
//! - `rtklib_encoded_ssr_high_rate.rtcm3`, written by RTKLIB's encoder from those
//!   corrections, with GPS, GLONASS, Galileo and SBAS high-rate clocks every 5 s, a
//!   Galileo high-rate clock of another IOD SSR, and observation epochs past the 10 s
//!   `MAXAGESSR_HRCLK`.
//! - `rtklib_encoded_ssr_has_grid.rtcm3`, GPS and Galileo corrections with zero rates on
//!   the Galileo HAS grid. The same corrections ingested as a HAS MT1 message, through
//!   [`SsrCorrectionStore::ingest_has_mt1`], give RTKLIB's states bit for bit.
//! - `SSRA02IGS0_2026181234930_1060.hex` with `BRDC00WRD_S_20261820000_G30_G31.rnx`.
//! - `rtklib_encoded_ssr_igs_beidou.rtcm3`, the SSRA03IGS0 stream with each BeiDou 1261
//!   frame replaced by an IGS SSR frame (4076 subtype 103) RTKLIB's encoder writes from the
//!   corrections BNC decodes from it, over the same navigation file and observation
//!   epochs. Only its BeiDou cases are in the fixture.
//!
//! RTKLIB demo5 cannot read the native BeiDou frames. It reads the real 1261 frames with a
//! 24-bit IOD CRC after each satellite's issue and adds one to the satellite number
//! (`decode_ssr4`: `np=6, ni=10, nj=24, offp=1`), a layout these frames do not have, so
//! the satellites and corrections it stores are not the frames'. The test checks that it
//! gives no BeiDou state there. Its IGS SSR decoder reads the BeiDou IOD and satellite
//! number, so the BeiDou states are compared through the IGS SSR stream. There, `seleph`
//! matches a BeiDou issue against the RINEX AODE (1 for every BeiDou record of the
//! navigation file), where IGS SSR states the IOD `mod(toe/720, 240)` the crate selects
//! by; the generator gives RTKLIB the AODE of the record of each IOD. The crate's states
//! from the IGS SSR frames and from the native 1261 frames, ingested in step, are both
//! RTKLIB's.

use super::*;
use crate::astro::time::RtklibEpoch;
use crate::has::{
    HasClockBlock, HasClockCorrection, HasClockSystem, HasMt1Header, HasMt1Message, HasOrbitBlock,
    HasOrbitCorrection,
};
use crate::rtcm::SsrStreamAssembler;
use serde_json::Value;

const ORACLE: &str = "ssr/rtklib_satpos_ssr_oracle.json";
const REAL_STREAM: &str = "ssr/SSRA03IGS0_2026188140760_3epoch.rtcm3";
const IGS_BEIDOU_STREAM: &str = "ssr/rtklib_encoded_ssr_igs_beidou.rtcm3";
const RTKLIB_COMMIT: &str = "75a2e56275485b21a67bd35bc94bbeb8936e1a74";

fn fixture_path(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn hex_f64(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().expect("hex bits"), 16).expect("bits"))
}

/// The stream's bytes; a `.hex` fixture holds one frame per line, with `#` comments.
fn stream_bytes(name: &str) -> Vec<u8> {
    let path = fixture_path(name);
    if !name.ends_with(".hex") {
        return std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let digits: Vec<u8> = text
        .lines()
        .filter(|line| !line.starts_with('#'))
        .flat_map(|line| line.bytes().filter(u8::is_ascii_hexdigit))
        .collect();
    digits
        .chunks(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).expect("ascii"), 16).unwrap())
        .collect()
}

/// The RTCM 3 frames of a stream and the byte offset each ends at.
fn frames_of(bytes: &[u8]) -> Vec<(usize, &[u8])> {
    let mut out = Vec::new();
    let mut at = 0;
    while at + 6 <= bytes.len() {
        assert_eq!(bytes[at], 0xD3, "frame preamble at byte {at}");
        let end = at + 6 + ((usize::from(bytes[at + 1] & 3) << 8) | usize::from(bytes[at + 2]));
        out.push((end, &bytes[at..end]));
        at = end;
    }
    assert_eq!(at, bytes.len());
    out
}

/// RTKLIB `satno2id` writes an SBAS satellite as its PRN, 120 to 158.
fn satellite(id: &str) -> GnssSatelliteId {
    match id.parse::<u8>() {
        Ok(prn) => GnssSatelliteId::new(GnssSystem::Sbas, prn - 100).expect("SBAS satellite"),
        Err(_) => id.parse().expect("satellite id"),
    }
}

fn epoch_query(whole: i64, fraction: f64) -> crate::astro::time::ExactEpochQuery {
    RtklibEpoch::new(whole, fraction)
        .and_then(RtklibEpoch::into_epoch_query)
        .expect("epoch query")
}

/// One case's RTKLIB state: position, velocity and clock.
struct RtklibState {
    position: [u64; 3],
    velocity: [u64; 3],
    clock: u64,
}

fn rtklib_state(value: &Value) -> Option<RtklibState> {
    let fields = value.as_array()?;
    let bits = |index: usize| hex_f64(&fields[index]).to_bits();
    Some(RtklibState {
        position: [bits(0), bits(1), bits(2)],
        velocity: [bits(3), bits(4), bits(5)],
        clock: bits(6),
    })
}

/// A HAS MT1 message holding the zero-rate orbit and clock corrections `store` holds for
/// its GPS and Galileo satellites, each value `k` times the HAS resolution (HAS SIS ICD
/// 1.0, Table 25 and 30: 0.0025 m radial and clock, 0.0080 m along and cross).
fn has_grid_message(store: &SsrCorrectionStore, toh_s: u16) -> HasMt1Message {
    let on_grid = |value: f64, scale: f64| -> Option<f64> {
        let k = (value / scale).round();
        let grid = f64::from(k as i32) * scale;
        // A zero RTCM term is stored negated, as -0; the HAS decoder gives +0.
        assert!(
            grid.to_bits() == value.to_bits() || (grid == 0.0 && value == 0.0),
            "{value} is not on the {scale} m grid"
        );
        Some(grid)
    };
    let mut orbit = Vec::new();
    let mut clock = Vec::new();
    for sat in store.corrections.keys().copied() {
        if !matches!(sat.system, GnssSystem::Gps | GnssSystem::Galileo) {
            continue;
        }
        let (Some(o), Some(c)) = (store.orbit(sat), store.clock(sat)) else {
            continue;
        };
        assert_eq!(
            [
                o.radial_rate_m_s,
                o.along_rate_m_s,
                o.cross_rate_m_s,
                c.c1_m_s,
                c.c2_m_s2
            ],
            [0.0; 5]
        );
        orbit.push(HasOrbitCorrection {
            sat,
            nav_message: 0,
            iode: o.iode,
            radial_m: on_grid(o.radial_m, 0.0025),
            along_m: on_grid(o.along_m, 0.0080),
            cross_m: on_grid(o.cross_m, 0.0080),
        });
        clock.push(HasClockCorrection {
            sat,
            nav_message: 0,
            correction_m: on_grid(c.c0_m, 0.0025),
            do_not_use: false,
        });
    }
    HasMt1Message {
        header: HasMt1Header {
            toh_s,
            mask: false,
            orbit: true,
            clock_full_set: true,
            clock_subset: false,
            code_bias: false,
            phase_bias: false,
            reserved: 0,
            mask_id: 1,
            iod_set_id: 1,
        },
        mask: None,
        orbit: Some(HasOrbitBlock {
            validity_interval: 7,
            records: orbit,
        }),
        clock_full_set: Some(HasClockBlock {
            validity_interval: 7,
            systems: vec![
                HasClockSystem {
                    system: GnssSystem::Gps,
                    multiplier_index: 0,
                },
                HasClockSystem {
                    system: GnssSystem::Galileo,
                    multiplier_index: 0,
                },
            ],
            records: clock,
        }),
        clock_subset: None,
        code_bias: None,
        phase_bias: None,
        padding_bits: Vec::new(),
    }
}

/// Compare one source's state for one case with RTKLIB's; push a line to `failures` for
/// each difference.
#[allow(clippy::too_many_arguments)]
fn compare_state(
    source: &SsrCorrectedEphemeris<'_>,
    sat: GnssSatelliteId,
    tx: (i64, f64),
    obs_whole: i64,
    expected: Option<&RtklibState>,
    label: &str,
    failures: &mut Vec<String>,
) -> bool {
    let tx_query = epoch_query(tx.0, tx.1);
    let obs_query = epoch_query(obs_whole, 0.0);
    let state = source
        .corrected_state_with_group_delay_checked_selected_query(sat, &tx_query, &obs_query)
        .unwrap_or_else(|e| panic!("{label}: {e}"))
        .value;
    match (expected, state) {
        (None, None) => false,
        (Some(expected), Some((position, clock, _))) => {
            if position.map(f64::to_bits) != expected.position {
                failures.push(format!("{label}: position {position:?}"));
            }
            if clock.to_bits() != expected.clock {
                failures.push(format!("{label}: clock {clock:e}"));
            }
            let orbit = source.store.orbit(sat).expect("stored orbit");
            let velocity = source
                .ssr_broadcast_state(
                    sat,
                    orbit,
                    tx.0 as f64 + tx.1,
                    obs_whole as f64,
                    Some(&tx_query),
                    Some(&obs_query),
                )
                .map(|state| state.velocity_m_s.map(f64::to_bits))
                .ok();
            if velocity != Some(expected.velocity) {
                failures.push(format!("{label}: velocity {velocity:?}"));
            }
            true
        }
        (expected, state) => {
            failures.push(format!(
                "{label}: RTKLIB state {}, crate state {state:?} ({:?})",
                expected.is_some(),
                source.applied_orbit_clock_status(sat, tx.0 as f64 + tx.1)
            ));
            false
        }
    }
}

/// Every SSR-corrected state of the fixture streams is RTKLIB `satposs`'s, bit for bit:
/// position, velocity and clock at the transmission epoch `satposs` forms, with the
/// broadcast record selected at the observation epoch; and where `satpos_ssr` gives no
/// state (no matching broadcast issue, a correction older than 90 s), the crate gives
/// none either. High-rate clocks apply while younger than 10 s and of the orbit's IOD
/// SSR, as `satpos_ssr` applies them. The epochs, issue and IOD SSR of the stored
/// corrections are those `decode_rtcm3` stores, and the transmission epoch the crate
/// forms from the pseudorange and the broadcast clock is the one `satposs` forms.
///
/// The BeiDou states of `rtklib_encoded_ssr_igs_beidou.rtcm3` are RTKLIB's, and so are the
/// crate's states for the same satellites and epochs from the native 1261 frames of
/// `SSRA03IGS0_2026188140760_3epoch.rtcm3`, which carry the same corrections.
///
/// The same corrections as a Galileo HAS MT1 message, through the HAS ingestion, give the
/// same states: the zero-rate GPS and Galileo corrections of
/// `rtklib_encoded_ssr_has_grid.rtcm3` lie on the HAS grid, so a HAS message holds the
/// values RTKLIB decodes from the RTCM frames, and HAS and RTCM SSR share the application
/// that forms the state.
#[test]
fn corrected_states_match_rtklib_satposs() {
    let oracle: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_path(ORACLE)).expect("read RTKLIB SSR oracle"),
    )
    .expect("parse RTKLIB SSR oracle");
    assert_eq!(oracle["provenance"]["commit"].as_str(), Some(RTKLIB_COMMIT));
    let mut failures = Vec::new();
    let mut matched = BTreeMap::<String, usize>::new();
    let mut has_matched = 0usize;
    let mut beidou_refused = 0usize;
    let mut native_beidou_matched = 0usize;
    for run in oracle["runs"].as_array().expect("runs") {
        let stream = run["stream"].as_str().expect("stream");
        let nav_name = run["nav"].as_str().expect("nav");
        let nav_text = std::fs::read_to_string(fixture_path(nav_name)).expect("read NAV");
        let broadcast = BroadcastEphemeris::from_nav(&nav_text).expect("parse NAV");
        let week_tow = &run["receiver_week_tow"];
        let receiver = GnssWeekTow::new(
            TimeScale::Gpst,
            week_tow[0].as_u64().expect("week") as u32,
            week_tow[1].as_f64().expect("tow"),
        )
        .expect("receiver time");
        let bytes = stream_bytes(stream);
        let frames = frames_of(&bytes);
        let mut store = SsrCorrectionStore::new();
        let mut next = 0;
        let mut has_store: Option<SsrCorrectionStore> = None;
        // For the IGS SSR BeiDou stream, the native stream it was written from, frame for
        // frame: the same frames but for each BeiDou 1261 frame and its IGS SSR one.
        let igs_beidou = stream == IGS_BEIDOU_STREAM;
        let native_bytes = if igs_beidou {
            stream_bytes(REAL_STREAM)
        } else {
            Vec::new()
        };
        let native_frames = igs_beidou.then(|| frames_of(&native_bytes));
        if let Some(native_frames) = &native_frames {
            assert_eq!(native_frames.len(), frames.len());
            let message_number =
                |frame: &[u8]| (u16::from(frame[3]) << 4) | u16::from(frame[4] >> 4);
            let mut replaced = 0;
            for ((_, igs), (_, native)) in frames.iter().zip(native_frames) {
                if message_number(native) == 1261 {
                    assert_eq!(message_number(igs), 4076);
                    replaced += 1;
                } else {
                    assert_eq!(igs, native);
                }
            }
            assert_eq!(replaced, 3);
        }
        let mut native_store = SsrCorrectionStore::new();
        for case in run["cases"].as_array().expect("cases") {
            let decoded = case[5].as_u64().expect("bytes decoded") as usize;
            while next < frames.len() && frames[next].0 <= decoded {
                for message in SsrStreamAssembler::new().push(frames[next].1) {
                    store
                        .ingest(&message.expect("decode SSR frame"), receiver)
                        .expect("ingest SSR frame");
                }
                if let Some(native_frames) = &native_frames {
                    for message in SsrStreamAssembler::new().push(native_frames[next].1) {
                        native_store
                            .ingest(&message.expect("decode SSR frame"), receiver)
                            .expect("ingest SSR frame");
                    }
                }
                next += 1;
            }
            assert_eq!(frames[next - 1].0, decoded, "{stream}: frame boundary");
            let sat = satellite(case[0].as_str().expect("sat"));
            let obs_whole = case[1].as_i64().expect("observation epoch");
            let pseudorange_m = hex_f64(&case[2]);
            let label = format!("{stream} {sat} at J2000 {obs_whole} s");

            if let Some(ssr) = case[6]
                .as_array()
                .filter(|_| sat.system != GnssSystem::BeiDou || igs_beidou)
            {
                let epoch = |index: usize| ssr[index].as_i64().map(|whole| whole as f64);
                let orbit = store.orbit(sat);
                let clock = store.clock(sat);
                assert_eq!(
                    orbit.map(|o| o.transmitted_epoch_j2000_s),
                    epoch(0),
                    "{label}: orbit epoch"
                );
                assert_eq!(
                    clock.map(|c| c.transmitted_epoch_j2000_s),
                    epoch(1),
                    "{label}: clock epoch"
                );
                // The latest high-rate clock, applied or not: RTKLIB holds one per satellite.
                let high_rate = store
                    .corrections
                    .get(&sat)
                    .and_then(|entry| entry.pending_high_rate);
                assert_eq!(
                    high_rate.map(|h| h.transmitted_epoch_j2000_s),
                    epoch(2),
                    "{label}: high-rate clock epoch"
                );
                if let Some(high_rate) = high_rate {
                    assert_eq!(
                        Some(u64::from(high_rate.iod_ssr)),
                        ssr[6].as_u64(),
                        "{label}: high-rate IOD SSR"
                    );
                }
                if let Some(orbit) = orbit {
                    assert_eq!(
                        Some(u64::from(orbit.iode)),
                        ssr[3].as_u64(),
                        "{label}: iode"
                    );
                }
            }

            let obs = RtklibEpoch::new(obs_whole, 0.0).expect("observation epoch");
            let approximate = obs
                .checked_add_seconds(-pseudorange_m / C_M_S)
                .expect("signal emission");
            let broadcast_clock = EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
                &broadcast,
                sat,
                &approximate
                    .into_epoch_query()
                    .expect("emission epoch query"),
                &obs.into_epoch_query().expect("observation epoch query"),
            )
            .unwrap_or_else(|e| panic!("{label}: broadcast clock: {e}"))
            .map(|clock| clock.value);
            let Some(tx_whole) = case[3].as_i64() else {
                assert_eq!(
                    broadcast_clock, None,
                    "{label}: RTKLIB has no broadcast clock"
                );
                assert!(case[7].is_null());
                continue;
            };
            let tx = (tx_whole, hex_f64(&case[4]));
            let formed = broadcast_clock
                .and_then(|dt| approximate.checked_add_seconds(-dt))
                .map(RtklibEpoch::parts);
            assert_eq!(
                formed.map(|(whole, fraction)| (whole, fraction.to_bits())),
                Some((tx.0, tx.1.to_bits())),
                "{label}: transmission epoch"
            );
            let expected = rtklib_state(&case[7]);
            if sat.system == GnssSystem::BeiDou && !igs_beidou {
                assert!(
                    expected.is_none(),
                    "{label}: RTKLIB applied a BeiDou correction"
                );
                beidou_refused += 1;
                continue;
            }
            if igs_beidou {
                assert_eq!(sat.system, GnssSystem::BeiDou);
                let native = SsrCorrectedEphemeris::new(&broadcast, &native_store);
                if compare_state(
                    &native,
                    sat,
                    tx,
                    obs_whole,
                    expected.as_ref(),
                    &format!("{label} (native 1261)"),
                    &mut failures,
                ) {
                    native_beidou_matched += 1;
                }
            }
            let source = SsrCorrectedEphemeris::new(&broadcast, &store);
            if compare_state(
                &source,
                sat,
                tx,
                obs_whole,
                expected.as_ref(),
                &label,
                &mut failures,
            ) {
                *matched
                    .entry(format!("{stream} {:?}", sat.system))
                    .or_default() += 1;
            }

            if stream.ends_with("rtklib_encoded_ssr_has_grid.rtcm3") && expected.is_some() {
                let has_store = has_store.get_or_insert_with(|| {
                    // The HAS reference epoch is the RTCM SSR epoch, 14:07:40 GPST: TOH
                    // 460 s into the hour, received one second later.
                    let reception =
                        GnssWeekTow::new(TimeScale::Gst, 2426, 223_661.0).expect("GST time");
                    let mut has = SsrCorrectionStore::new();
                    has.ingest_has_mt1(&has_grid_message(&store, 460), reception)
                        .expect("ingest HAS MT1");
                    has
                });
                let rtcm_orbit = store.orbit(sat).expect("RTCM orbit");
                let has_orbit = has_store.orbit(sat).expect("HAS orbit");
                assert_eq!(has_orbit.solution.source, SsrSource::GalileoHas);
                assert_eq!(
                    has_orbit.ref_epoch_j2000_s, rtcm_orbit.transmitted_epoch_j2000_s,
                    "{label}: HAS reference epoch"
                );
                let has_source = SsrCorrectedEphemeris::new(&broadcast, has_store);
                let label = format!("{label} (HAS)");
                if compare_state(
                    &has_source,
                    sat,
                    tx,
                    obs_whole,
                    expected.as_ref(),
                    &label,
                    &mut failures,
                ) {
                    has_matched += 1;
                }
            }
        }
        assert_eq!(next, frames.len(), "{stream}: every frame decoded");
    }
    assert!(
        failures.is_empty(),
        "{} differences from RTKLIB satposs:\n{}",
        failures.len(),
        failures
            .iter()
            .take(40)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    let count = |key: &str| matched.get(key).copied().unwrap_or(0);
    let real = REAL_STREAM;
    let high_rate = "ssr/rtklib_encoded_ssr_high_rate.rtcm3";
    assert_eq!(count(&format!("{real} Gps")), 300);
    assert_eq!(count(&format!("{real} Glonass")), 160);
    assert_eq!(count(&format!("{real} Galileo")), 298);
    assert_eq!(count(&format!("{high_rate} Gps")), 330);
    assert_eq!(count(&format!("{high_rate} Glonass")), 176);
    assert_eq!(count(&format!("{high_rate} Galileo")), 271);
    assert_eq!(count(&format!("{high_rate} Sbas")), 33);
    assert_eq!(count("ssr/rtklib_encoded_ssr_has_grid.rtcm3 Gps"), 120);
    assert_eq!(count("ssr/rtklib_encoded_ssr_has_grid.rtcm3 Galileo"), 96);
    assert_eq!(count("ssr/SSRA02IGS0_2026181234930_1060.hex Gps"), 6);
    assert_eq!(count(&format!("{IGS_BEIDOU_STREAM} BeiDou")), 200);
    assert_eq!(native_beidou_matched, 200);
    assert_eq!(has_matched, 216);
    assert_eq!(beidou_refused, 76);
}
