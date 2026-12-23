use std::path::PathBuf;

use serde_json::Value;
use sidereon_core::astro::time::{GnssWeekTow, TimeScale};
use sidereon_core::constants::{
    BDS_EPOCH_MINUS_GPS_EPOCH_S, GPST_MINUS_BDT_S, GPS_EPOCH_TO_J2000_S, SECONDS_PER_WEEK,
};
use sidereon_core::ephemeris::{BroadcastEphemeris, BroadcastRecord, EphemerisSource, Sp3};
use sidereon_core::rtcm::{
    decode_messages, message_number, BeidouEphemeris, FrameScanner, GalileoFnavEphemeris, Message,
};
use sidereon_core::GnssSystem;

const GPS_WEEK_AT_BCEP_CAPTURE: u32 = 2426;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn hex_bytes(line: &str) -> Vec<u8> {
    assert_eq!(line.len() % 2, 0, "hex line must have whole bytes");
    (0..line.len())
        .step_by(2)
        .map(|idx| u8::from_str_radix(&line[idx..idx + 2], 16).expect("valid hex byte"))
        .collect()
}

fn load_rtcm_frames(name: &str) -> Vec<Vec<u8>> {
    let text = std::fs::read_to_string(fixture_path(name)).expect("read RTCM fixture");
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(hex_bytes)
        .collect()
}

const GMSD7: &str = "rtcm/gmsd7_20121014.rtcm3";
const GPST_ORIGIN_UNIX_S: i64 = 315_964_800;

fn oracle_ephemerides(
    name: &str,
    bytes: &[u8],
    expect_type: impl Fn(u16) -> bool,
) -> Vec<(Message, Value)> {
    let text = std::fs::read_to_string(fixture_path(name)).expect("read RTKLIB fixture");
    let rows: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("RTKLIB ephemeris"))
        .collect();
    let frames: Vec<_> = FrameScanner::new(bytes)
        .filter(|frame| expect_type(message_number(frame.body).expect("message number")))
        .collect();
    assert!(!frames.is_empty(), "{name}");
    assert_eq!(frames.len(), rows.len(), "{name}");
    frames
        .into_iter()
        .zip(rows)
        .map(|(frame, row)| {
            let offset = frame.body.as_ptr() as usize - bytes.as_ptr() as usize - 3;
            let message = Message::decode(frame.body).expect("decode ephemeris");
            assert_eq!(row["offset"].as_u64(), Some(offset as u64), "{name}");
            assert_eq!(
                row["type"].as_u64(),
                Some(u64::from(message.message_number())),
                "{name} at {offset}"
            );
            assert_eq!(row["ret"].as_i64(), Some(2), "{name} at {offset}");
            (message, row)
        })
        .collect()
}

fn oracle_bits(field: &Value) -> u64 {
    u64::from_str_radix(field.as_str().expect("hex binary64 bits"), 16).expect("hex binary64 bits")
}

fn oracle_seconds_from_gps_origin(time: &Value) -> f64 {
    (time[0].as_i64().expect("whole second") - GPST_ORIGIN_UNIX_S) as f64
        + f64::from_bits(oracle_bits(&time[1]))
}

fn seconds_since_gpst_origin(epoch: GnssWeekTow) -> f64 {
    let bdt_offset = if epoch.system == TimeScale::Bdt {
        BDS_EPOCH_MINUS_GPS_EPOCH_S + GPST_MINUS_BDT_S
    } else {
        0.0
    };
    (f64::from(epoch.week) * SECONDS_PER_WEEK + bdt_offset) + epoch.tow_s
}

fn assert_rtklib_broadcast_record(record: BroadcastRecord, e: &Value, at: &str) {
    assert_eq!(
        e["sat"].as_str(),
        Some(record.satellite_id.to_string().as_str()),
        "{at}"
    );
    assert_eq!(
        e["iode"].as_u64(),
        record.issue_of_data.map(|issue| u64::from(issue.issue)),
        "{at}: IODE"
    );
    assert_eq!(
        e["week"].as_u64(),
        Some(u64::from(record.week)),
        "{at}: week"
    );
    let accuracy = record.sv_accuracy_m.expect("broadcast accuracy");
    assert_eq!(
        (accuracy * accuracy).to_bits(),
        oracle_bits(&e["variance"]),
        "{at}: accuracy"
    );
    let health = e["svh"].as_u64().expect("health word");
    let expected_health = if record.satellite_id.system == GnssSystem::Galileo {
        f64::from(u8::from(health != 0))
    } else {
        health as f64
    };
    assert_eq!(
        record.sv_health.to_bits(),
        expected_health.to_bits(),
        "{at}: health"
    );
    for (key, actual) in [
        (
            "code",
            record
                .l2_codes()
                .or_else(|| record.galileo_data_sources().map(f64::from)),
        ),
        ("iodc", record.iodc().or_else(|| record.beidou_aodc())),
        ("flag", record.l2p_data_flag()),
    ] {
        if let Some(actual) = actual {
            assert_eq!(
                actual.to_bits(),
                e[key].as_f64().expect(key).to_bits(),
                "{at}: {key}"
            );
        }
    }
    let fit = oracle_bits(&e["fit"]);
    assert_eq!(
        record
            .fit_interval_s
            .map(|seconds| (seconds / 3600.0).to_bits()),
        (fit != 0).then_some(fit),
        "{at}: fit"
    );
    for (key, epoch) in [("toe", record.toe), ("toc", record.toc)] {
        assert_eq!(
            seconds_since_gpst_origin(epoch).to_bits(),
            oracle_seconds_from_gps_origin(&e[key]).to_bits(),
            "{at}: {key}"
        );
    }
    let el = record.elements;
    let clock = record.clock;
    let delays = record.group_delays;
    let (tgd0, tgd1) = match record.satellite_id.system {
        GnssSystem::Galileo => (delays.galileo_bgd_e5a_e1_s, delays.galileo_bgd_e5b_e1_s),
        GnssSystem::BeiDou => (delays.beidou_tgd1_s, delays.beidou_tgd2_s),
        _ => (delays.gps_tgd_s, None),
    };
    for (key, value) in [
        ("A", el.sqrt_a * el.sqrt_a),
        ("e", el.e),
        ("i0", el.i0),
        ("OMG0", el.omega0),
        ("omg", el.omega),
        ("M0", el.m0),
        ("deln", el.delta_n),
        ("OMGd", el.omega_dot),
        ("idot", el.idot),
        ("crc", el.crc),
        ("crs", el.crs),
        ("cuc", el.cuc),
        ("cus", el.cus),
        ("cic", el.cic),
        ("cis", el.cis),
        ("toes", el.toe_sow),
        ("f0", clock.af0),
        ("f1", clock.af1),
        ("f2", clock.af2),
        ("tgd0", tgd0.expect("TGD")),
        ("tgd1", tgd1.unwrap_or(0.0)),
    ] {
        assert_eq!(value.to_bits(), oracle_bits(&e[key]), "{at}: {key}");
    }
    let week_start = seconds_since_gpst_origin(GnssWeekTow {
        tow_s: 0.0,
        ..record.toc
    });
    assert_eq!(
        clock.toc_sow.to_bits(),
        (oracle_seconds_from_gps_origin(&e["toc"]) - week_start).to_bits(),
        "{at}: toc_sow"
    );
}

fn gmsd7_ephemerides() -> Vec<(Message, Value)> {
    let stream = std::fs::read(fixture_path(GMSD7)).expect("read GMSD7");
    oracle_ephemerides(
        &format!("{GMSD7}.ephemeris.rtklib.jsonl"),
        &stream,
        |kind| matches!(kind, 1019 | 1020),
    )
}

// All GPS, BeiDou and QZSS clocks in the captures have a_f2 = 0.
#[test]
fn nonzero_clock_drift_rates_match_rtklib() {
    let name = "rtcm/rtklib_encoded_af2.rtcm3";
    let bytes = std::fs::read(fixture_path(name)).expect("read clock frames");
    let frames = oracle_ephemerides(&format!("{name}.rtklib.jsonl"), &bytes, |_| true);
    assert_eq!(frames.len(), 3);
    let mut actual = Vec::new();
    let mut expected = Vec::new();
    for ((message, row), number) in frames.into_iter().zip([1019, 1042, 1044]) {
        assert_eq!(message.message_number(), number);
        let (raw, record) = match message {
            Message::GpsEphemeris(e) => (e.a_f2, e.to_broadcast_record(GPS_WEEK_AT_BCEP_CAPTURE)),
            Message::BeidouEphemeris(e) => (e.a_f2, e.to_broadcast_record()),
            Message::QzssEphemeris(e) => (e.a_f2, e.to_broadcast_record(GPS_WEEK_AT_BCEP_CAPTURE)),
            _ => panic!("unexpected clock frame {number}"),
        };
        assert_eq!(raw, 1, "{number}");
        actual.push(record.expect("broadcast record").clock.af2.to_bits());
        expected.push(oracle_bits(&row["eph"]["f2"]));
    }
    assert_eq!(actual, expected, "1019, 1042 and 1044 clock drift rates");
}

#[test]
fn gps_ephemerides_match_rtklib() {
    let mut count = 0;
    for (message, row) in gmsd7_ephemerides() {
        let Message::GpsEphemeris(e) = message else {
            continue;
        };
        // The 2012-10-14 capture straddles GPS weeks 1709 and 1710, both in
        // the first 1024-week era after the rollover.
        let record = e
            .to_broadcast_record(1024 + u32::from(e.week_number))
            .expect("1019 record");
        assert_rtklib_broadcast_record(
            record,
            &row["eph"],
            &format!("{GMSD7} at {}", row["offset"]),
        );
        count += 1;
    }
    assert_eq!(count, 15);
}

#[test]
fn glonass_ephemerides_match_rtklib() {
    let mut count = 0;
    for (message, row) in gmsd7_ephemerides() {
        let Message::GlonassEphemeris(e) = message else {
            continue;
        };
        let rx_week = row["week"].as_u64().expect("receiver week") as f64;
        let rx_tow = f64::from_bits(oracle_bits(&row["tow"]));
        let record = e
            .to_broadcast_record((rx_week * SECONDS_PER_WEEK - GPS_EPOCH_TO_J2000_S) + rx_tow)
            .expect("1020 record");
        let g = &row["geph"];
        let at = format!("{GMSD7} at {}", row["offset"]);
        assert_eq!(
            g["sat"].as_str(),
            Some(record.satellite_id.to_string().as_str()),
            "{at}"
        );
        let health = g["svh"].as_u64().expect("GLONASS health");
        let channel = g["frq"].as_i64().expect("GLONASS frequency channel");
        assert_eq!(i64::from(record.freq_channel), channel, "{at}");
        assert_eq!(i64::from(record.stated_freq_channel), channel, "{at}");
        // decode_type1020 takes M from the first two bits of N_t. R06's
        // transmitted M is 1 even though those bits are zero.
        let flags = g["flags"].as_u64().expect("status flags");
        if g["sat"].as_str() == Some("R06") {
            assert_eq!(e.m_m, 1, "{at}: transmitted M");
            assert_eq!(flags >> 7, 0, "{at}: RTKLIB M");
        }
        let status_flags = (flags & 0x7f) | (u64::from(e.m_m) << 7);
        let toe_utc = oracle_seconds_from_gps_origin(&g["toe_utc"]) - GPS_EPOCH_TO_J2000_S;
        for (field, actual, expected) in [
            ("toe_utc", record.toe_utc_j2000_s, toe_utc),
            ("epoch_utc", record.epoch_utc_j2000_s, toe_utc),
            (
                "toe",
                record.toe_gpst_j2000_s(),
                oracle_seconds_from_gps_origin(&g["toe"]) - GPS_EPOCH_TO_J2000_S,
            ),
            (
                "tof",
                record.message_frame_time_s.expect("GLONASS frame time"),
                oracle_seconds_from_gps_origin(&g["tof_utc"]).rem_euclid(SECONDS_PER_WEEK),
            ),
            ("Bn", record.sv_health, (health & 1) as f64),
            (
                "taun",
                -record.clk_bias,
                f64::from_bits(oracle_bits(&g["taun"])),
            ),
            (
                "gamn",
                record.gamma_n,
                f64::from_bits(oracle_bits(&g["gamn"])),
            ),
            (
                "dtaun",
                record.l1_l2_group_delay_s().expect("GLONASS group delay"),
                f64::from_bits(oracle_bits(&g["dtaun"])),
            ),
            (
                "age",
                record.age_days.expect("GLONASS age"),
                g["age"].as_f64().expect("age"),
            ),
            (
                "sva",
                record.urai.expect("GLONASS URAI"),
                g["sva"].as_f64().expect("sva"),
            ),
            (
                "status flags",
                record.status_flags.expect("GLONASS status flags"),
                status_flags as f64,
            ),
            (
                "health flags",
                record.health_flags.expect("GLONASS health flags"),
                (health >> 1) as f64,
            ),
        ] {
            assert_eq!(actual.to_bits(), expected.to_bits(), "{at}: {field}");
        }
        for (field, vector) in [
            ("pos", record.pos_m),
            ("vel", record.vel_m_s),
            ("acc", record.acc_m_s2),
        ] {
            for (axis, value) in vector.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    oracle_bits(&g[field][axis]),
                    "{at}: {field}[{axis}]"
                );
            }
        }
        count += 1;
    }
    assert_eq!(count, 16);
}

fn check_hex_ephemerides(name: &str, number: u16, count: usize) {
    let bytes = load_rtcm_frames(name).concat();
    let rows = oracle_ephemerides(&format!("{name}.rtklib.jsonl"), &bytes, |_| true);
    assert_eq!(rows.len(), count, "{name}");
    for (message, row) in rows {
        assert_eq!(message.message_number(), number, "{name}");
        let record = match message {
            Message::BeidouEphemeris(e) => e.to_broadcast_record(),
            Message::QzssEphemeris(e) => e.to_broadcast_record(GPS_WEEK_AT_BCEP_CAPTURE),
            Message::GalileoFnavEphemeris(e) => e.to_broadcast_record(),
            Message::GalileoInavEphemeris(e) => e.to_broadcast_record(),
            _ => panic!("unexpected ephemeris in {name}"),
        }
        .expect("broadcast record");
        assert_rtklib_broadcast_record(
            record,
            &row["eph"],
            &format!("{name} at {}", row["offset"]),
        );
    }
}

#[test]
fn beidou_ephemerides_match_rtklib() {
    check_hex_ephemerides("rtcm/BCEP00BKG0_20260708_1636_1042_frames.hex", 1042, 5);
}

#[test]
fn qzss_ephemerides_match_rtklib() {
    check_hex_ephemerides("rtcm/BCEP00BKG0_20260708_1636_1044_frames.hex", 1044, 4);
}

#[test]
fn galileo_fnav_ephemerides_match_rtklib() {
    check_hex_ephemerides("rtcm/BCEP00BKG0_20260708_1636_1045_frames.hex", 1045, 4);
}

#[test]
fn galileo_inav_ephemerides_match_rtklib() {
    check_hex_ephemerides("rtcm/SSRA00EUH0_20260708_1402_1046_frames.hex", 1046, 8);
}

fn load_sp3(name: &str) -> Sp3 {
    let bytes = std::fs::read(fixture_path(name)).expect("read SP3 fixture");
    Sp3::parse(&bytes).expect("parse SP3 trim")
}

fn toe_j2000_s(record: &BroadcastRecord) -> f64 {
    let continuous = f64::from(record.week) * SECONDS_PER_WEEK + record.elements.toe_sow;
    if record.satellite_id.system == GnssSystem::BeiDou {
        continuous + BDS_EPOCH_MINUS_GPS_EPOCH_S + GPST_MINUS_BDT_S - GPS_EPOCH_TO_J2000_S
    } else {
        continuous - GPS_EPOCH_TO_J2000_S
    }
}

/// The comparison epoch: `toe`, or one second after it for Galileo, since the store
/// serves a Galileo record only after its `toe`, as RTKLIB `seleph` skips a record
/// whose age of data is not positive.
fn query_j2000_s(record: &BroadcastRecord) -> f64 {
    if record.satellite_id.system == GnssSystem::Galileo {
        toe_j2000_s(record) + 1.0
    } else {
        toe_j2000_s(record)
    }
}

fn position_error_m(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn assert_sp3_agreement(records: Vec<BroadcastRecord>, sp3: &Sp3, ceiling_m: f64) -> (usize, f64) {
    let mut broadcast = BroadcastEphemeris::new(records.clone()).expect("build broadcast store");
    // Every decoded record is evaluated, whatever health it states.
    broadcast.set_selection_policy(
        sidereon_core::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference,
    );
    let mut max_error_m = 0.0_f64;
    for record in &records {
        let query = query_j2000_s(record);
        let (broadcast_position, _) = broadcast
            .position_clock_at_j2000_s(record.satellite_id, query)
            .expect("broadcast state at toe");
        let precise = sp3
            .position_at_j2000_seconds(record.satellite_id, query)
            .expect("SP3 state at toe");
        let error_m = position_error_m(broadcast_position, precise.position.as_array());
        max_error_m = max_error_m.max(error_m);
        assert!(
            error_m < ceiling_m,
            "{} broadcast-vs-SP3 error {error_m:.3} m exceeds {ceiling_m:.1} m ceiling",
            record.satellite_id
        );
    }
    (records.len(), max_error_m)
}

fn assert_corrupted_breaks_sp3(
    record: BroadcastRecord,
    sp3: &Sp3,
    ceiling_m: f64,
    min_break_m: f64,
) {
    let bad_broadcast = BroadcastEphemeris::new(vec![record]).expect("build corrupted store");
    let query = query_j2000_s(&record);
    let (bad_position, _) = bad_broadcast
        .position_clock_at_j2000_s(record.satellite_id, query)
        .expect("corrupted broadcast state at toe");
    let precise = sp3
        .position_at_j2000_seconds(record.satellite_id, query)
        .expect("SP3 state for corrupted comparison");
    let corrupted_error_m = position_error_m(bad_position, precise.position.as_array());
    assert!(
        corrupted_error_m > min_break_m.max(ceiling_m),
        "corrupted sqrtA should break the SP3 oracle, got {corrupted_error_m:.3} m"
    );
}

#[test]
fn real_beidou_1042_decodes_and_propagates_against_sp3() {
    let frames = load_rtcm_frames("rtcm/BCEP00BKG0_20260708_1636_1042_frames.hex");
    let mut raw_messages = Vec::new();
    let mut records = Vec::new();

    for frame in &frames {
        let messages = decode_messages(frame).expect("fixture frame decodes in full");
        assert_eq!(messages.len(), 1, "each fixture frame carries one message");
        let Message::BeidouEphemeris(eph) = &messages[0] else {
            panic!("expected BeiDou 1042");
        };
        assert_eq!(messages[0].to_frame().expect("re-frame 1042"), *frame);
        assert!(
            eph.sqrt_a > 2_700_000_000 && eph.eccentricity > 0,
            "decoded orbital fields must be non-trivial"
        );
        raw_messages.push(eph.clone());
        records.push(eph.to_broadcast_record().expect("1042 to broadcast record"));
    }

    assert!(
        records
            .iter()
            .all(|record| record.satellite_id.system == GnssSystem::BeiDou),
        "fixture should contain only BeiDou ephemerides"
    );

    let sp3 = load_sp3("sp3/GRG0OPSULT_20261880600_02D_05M_ORB_C19_C23_E02_E05_1500_1730.SP3");
    // BeiDou broadcast D1/D2 orbits should be close to the same-day GRG
    // ultra-rapid SP3. The 100 m loose ceiling matches broadcast-ephemeris
    // accuracy expectations while still allowing product differences.
    let (count, max_error_m) = assert_sp3_agreement(records, &sp3, 100.0);

    let mut corrupted: BeidouEphemeris = raw_messages[0].clone();
    corrupted.sqrt_a += 50_000_000;
    assert_corrupted_breaks_sp3(
        corrupted
            .to_broadcast_record()
            .expect("corrupted 1042 still maps to a record"),
        &sp3,
        100.0,
        100_000.0,
    );

    eprintln!("BeiDou 1042 SP3 validation: {count} records, max error {max_error_m:.3} m");
}

#[test]
fn real_qzss_1044_decodes_and_propagates_against_sp3() {
    let frames = load_rtcm_frames("rtcm/BCEP00BKG0_20260708_1636_1044_frames.hex");
    let mut raw_messages = Vec::new();
    let mut records = Vec::new();

    for frame in &frames {
        let messages = decode_messages(frame).expect("fixture frame decodes in full");
        assert_eq!(messages.len(), 1, "each fixture frame carries one message");
        let Message::QzssEphemeris(eph) = &messages[0] else {
            panic!("expected QZSS 1044");
        };
        assert_eq!(messages[0].to_frame().expect("re-frame 1044"), *frame);
        assert!(
            eph.sqrt_a > 2_700_000_000 && eph.eccentricity > 0,
            "decoded orbital fields must be non-trivial"
        );
        raw_messages.push(eph.clone());
        records.push(
            eph.to_broadcast_record(GPS_WEEK_AT_BCEP_CAPTURE)
                .expect("1044 to broadcast record"),
        );
    }

    assert!(
        records
            .iter()
            .all(|record| record.satellite_id.system == GnssSystem::Qzss),
        "fixture should contain only QZSS ephemerides"
    );

    let sp3 = load_sp3("sp3/qzu24263_06_J02_J04_J08_1500_1900.sp3");
    // QZSS is compared against the official QZU 15-minute ultra-rapid SP3. The
    // 100 m loose ceiling is wide for broadcast ephemeris but catches scale
    // mistakes, including the t_oe conversion exercised by this capture.
    let (count, max_error_m) = assert_sp3_agreement(records, &sp3, 100.0);

    let mut corrupted = raw_messages[0].clone();
    corrupted.sqrt_a += 50_000_000;
    assert_corrupted_breaks_sp3(
        corrupted
            .to_broadcast_record(GPS_WEEK_AT_BCEP_CAPTURE)
            .expect("corrupted 1044 still maps to a record"),
        &sp3,
        100.0,
        100_000.0,
    );

    eprintln!("QZSS 1044 SP3 validation: {count} records, max error {max_error_m:.3} m");
}

#[test]
fn real_galileo_fnav_1045_decodes_and_propagates_against_sp3() {
    let frames = load_rtcm_frames("rtcm/BCEP00BKG0_20260708_1636_1045_frames.hex");
    let mut raw_messages = Vec::new();
    let mut records = Vec::new();

    for frame in &frames {
        let messages = decode_messages(frame).expect("fixture frame decodes in full");
        assert_eq!(messages.len(), 1, "each fixture frame carries one message");
        let Message::GalileoFnavEphemeris(eph) = &messages[0] else {
            panic!("expected Galileo F/NAV 1045");
        };
        assert_eq!(messages[0].to_frame().expect("re-frame 1045"), *frame);
        assert!(
            eph.sqrt_a > 2_800_000_000 && eph.eccentricity > 0,
            "decoded orbital fields must be non-trivial"
        );
        raw_messages.push(eph.clone());
        records.push(eph.to_broadcast_record().expect("1045 to broadcast record"));
    }

    assert!(
        records
            .iter()
            .all(|record| record.satellite_id.system == GnssSystem::Galileo),
        "fixture should contain only Galileo ephemerides"
    );
    let sp3 = load_sp3("sp3/GRG0OPSULT_20261880600_02D_05M_ORB_C19_C23_E02_E05_1500_1730.SP3");
    // Galileo F/NAV uses the same broadcast dynamics as I/NAV and is compared
    // against GRG ultra-rapid SP3 with the same 100 m loose ceiling as 1046.
    let (count, max_error_m) = assert_sp3_agreement(records, &sp3, 100.0);

    let mut corrupted: GalileoFnavEphemeris = raw_messages[0].clone();
    corrupted.sqrt_a += 50_000_000;
    assert_corrupted_breaks_sp3(
        corrupted
            .to_broadcast_record()
            .expect("corrupted 1045 still maps to a record"),
        &sp3,
        100.0,
        100_000.0,
    );

    eprintln!("Galileo F/NAV 1045 SP3 validation: {count} records, max error {max_error_m:.3} m");
}
