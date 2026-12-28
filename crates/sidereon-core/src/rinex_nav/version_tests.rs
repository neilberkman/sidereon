//! What a file of one version states in the way of another: converted, refused by name,
//! or kept as it was read.

use super::*;

const V2_10: NavVersion = NavVersion::new(2, 10);
const V2_11: NavVersion = NavVersion::new(2, 11);
const V3_04: NavVersion = NavVersion::new(3, 4);
const V4_00: NavVersion = NavVersion::new(4, 0);
const V4_01: NavVersion = NavVersion::new(4, 1);
const V4_02: NavVersion = NavVersion::new(4, 2);

const DAY_S: f64 = 86_400.0;

fn header(version: NavVersion, file_type: char) -> NavHeader {
    let mut header = NavHeader::new(version);
    if version.major == 2 {
        header.file_type = file_type;
        header.satellite_system = None;
    }
    header
}

/// The one entry of a file with `header` and `entry`, written and read.
fn written(entry: &NavEntry, header: &NavHeader) -> Result<NavEntry, NavWriteError> {
    let mut file = NavFile::new(header.clone());
    file.entries.push(entry.clone());
    let checked = file.check_entry(entry);
    let text = encode_nav_file(&file);
    assert_eq!(checked, text.clone().map(|_| ()));
    let read = parse_nav_file(&text?).expect("read the written file");
    assert_eq!(read.entries.len(), 1);
    Ok(read.entries[0].clone())
}

#[track_caller]
fn assert_refused(result: Result<NavEntry, NavWriteError>, names: &str) {
    match result {
        Err(NavWriteError::NotRepresentable { reason, .. }) => {
            assert!(reason.contains(names), "{names}: {reason}");
        }
        other => panic!("{names}: {other:?}"),
    }
}

/// A GLONASS record on `day` of June 2020 at `hour`; 2020-06-21 is a Sunday.
fn glonass(day: u8, hour: u8, frame_time: Option<f64>) -> GlonassRecord {
    let utc =
        crate::astro::time::civil::j2000_seconds(2020, 6, i32::from(day), i32::from(hour), 0, 0.0);
    GlonassRecord {
        satellite_id: GnssSatelliteId::new(GnssSystem::Glonass, 1).unwrap(),
        toe_utc_j2000_s: utc,
        epoch_utc_j2000_s: utc,
        pos_m: [1.0e7, 2.0e7, -3.0e6],
        vel_m_s: [1.0e3, 2.0e3, -3.0e3],
        acc_m_s2: [0.0; 3],
        clk_bias: 1.0e-5,
        gamma_n: 0.0,
        sv_health: 0.0,
        freq_channel: 1,
        stated_freq_channel: 1,
        message_frame_time_s: frame_time,
        age_days: Some(0.0),
        status_flags: None,
        l1_l2_group_delay_field_s: None,
        urai: None,
        health_flags: None,
    }
}

fn frame_time(entry: &NavEntry) -> Option<f64> {
    match &entry.item {
        NavItem::Glonass(record) => record.message_frame_time_s,
        NavItem::Sbas(record) => record.message_frame_time_s,
        other => panic!("{other:?}"),
    }
}

/// The frame time counts from the start of the UTC day in RINEX 2 and from the start of
/// the week in 3 and 4. Both numbers of one instant are written as the number of the
/// version.
#[test]
fn a_glonass_frame_time_is_written_in_the_unit_of_the_version() {
    // Day of June 2020 and hour of the epoch, the second of the week, the second of the day.
    let cases = [
        (24, 12, 3.0 * DAY_S + 41_400.0, 41_400.0),
        // Before midnight, for an epoch after it.
        (24, 0, 2.0 * DAY_S + 86_370.0, 86_370.0),
        // After midnight, for an epoch before it.
        (23, 23, 3.0 * DAY_S + 30.0, 30.0),
        // The week turns between the two.
        (21, 0, 6.0 * DAY_S + 86_370.0, 86_370.0),
        (27, 23, 30.0, 30.0),
        // On a Sunday both numbers are one.
        (21, 12, 41_400.0, 41_400.0),
        (24, 12, 3.0 * DAY_S + 41_400.5, 41_400.5),
    ];
    for (day, hour, of_week, of_day) in cases {
        for stated in [of_week, of_day] {
            let entry = NavEntry::new(NavItem::Glonass(glonass(day, hour, Some(stated))));
            for version in [V2_10, V2_11] {
                let read = written(&entry, &header(version, 'G')).expect("RINEX 2");
                assert_eq!(
                    frame_time(&read),
                    Some(of_day),
                    "{version} {day} {hour} {stated}"
                );
            }
            for version in [V3_04, NavVersion::new(3, 5), V4_00, V4_02] {
                let read = written(&entry, &header(version, 'N')).expect("RINEX 3 and 4");
                assert_eq!(
                    frame_time(&read),
                    Some(of_week),
                    "{version} {day} {hour} {stated}"
                );
            }
        }
    }
    let entry = NavEntry::new(NavItem::Glonass(glonass(24, 12, None)));
    for version in [V2_11, V3_04, V4_02] {
        let read = written(&entry, &header(version, 'G')).expect("a blank time");
        assert_eq!(frame_time(&read), None);
    }
}

/// A number that is no time near the epoch, or could be of two days, is refused with the
/// field.
#[test]
fn a_glonass_frame_time_that_names_no_one_instant_is_refused() {
    let refused = |hour, time, version| {
        let entry = NavEntry::new(NavItem::Glonass(glonass(24, hour, Some(time))));
        assert_refused(
            written(&entry, &header(version, 'G')),
            "message_frame_time_s",
        );
    };
    // A second of the week a day from the epoch, exactly half a day from it, and the
    // value of a time that is not known.
    refused(12, 5.0 * DAY_S, V2_11);
    refused(12, 3.0 * DAY_S, V2_11);
    refused(12, 0.9999e9, V2_11);
    refused(12, f64::NAN, V2_11);
    // Midnight is half a day from noon, on both sides.
    refused(12, 0.0, V3_04);
    refused(12, f64::NAN, V3_04);
    // RINEX 3 and 4 have the value of a time that is not known.
    let entry = NavEntry::new(NavItem::Glonass(glonass(24, 12, Some(0.9999e9))));
    for version in [V3_04, V4_02] {
        let read = written(&entry, &header(version, 'N')).expect("not known");
        assert_eq!(frame_time(&read), Some(0.9999e9));
    }
}

/// The records of the fixtures come back from RINEX 2 as they were.
#[test]
fn glonass_records_of_the_fixtures_return_from_rinex_2() {
    let mut returned = 0;
    for path in super::tests::all_nav_fixture_paths() {
        let source = parse_nav_file(&std::fs::read_to_string(path).unwrap()).unwrap();
        for record in source.glonass_records() {
            let record = GlonassRecord {
                status_flags: None,
                l1_l2_group_delay_field_s: None,
                urai: None,
                health_flags: None,
                ..record
            };
            let entry = NavEntry::new(NavItem::Glonass(record));
            let second = written(&entry, &header(V2_11, 'G')).expect("RINEX 2");
            let time = frame_time(&second).expect("a stated time");
            assert!((0.0..DAY_S).contains(&time), "{time}");
            assert_eq!(second.departures, Vec::new());
            let back = written(&second, &header(V3_04, 'N')).expect("RINEX 3");
            assert_eq!(back.item, entry.item, "{path}");
            returned += 1;
        }
    }
    assert!(returned > 500, "{returned}");
}

/// Lines that state a frame time in the way of the other versions come back byte for
/// byte, and the strict reader takes them.
#[test]
fn a_file_with_the_other_frame_time_comes_back_byte_for_byte() {
    // A second of the week in RINEX 2: listed as a departure, and mended when the record
    // is written from its fields.
    let mut file = NavFile::new(header(V2_11, 'G'));
    file.entries = vec![NavEntry::new(NavItem::Glonass(glonass(
        24,
        12,
        Some(41_400.0),
    )))];
    let text = encode_nav_file(&file)
        .unwrap()
        .replace(" 4.140000000000e+04", " 3.006000000000e+05");
    let mut read = parse_nav_file(&text).unwrap();
    assert_eq!(frame_time(&read.entries[0]), Some(300_600.0));
    assert_eq!(encode_nav_file(&read).unwrap(), text);
    assert_eq!(parse_glonass(&text).expect("strict").len(), 1);
    let departures = read.departures();
    assert_eq!(departures.len(), 1);
    assert_eq!(
        departures[0].error.to_string(),
        "record for R01 states a message frame time beyond the day, which the version of the \
         file does not have"
    );
    let NavItem::Glonass(record) = &mut read.entries[0].item else {
        panic!("GLONASS");
    };
    record.clk_bias = 2.0e-5;
    let changed = parse_nav_file(&encode_nav_file(&read).unwrap()).unwrap();
    assert_eq!(frame_time(&changed.entries[0]), Some(41_400.0));

    // A second of the day in RINEX 3 stays what the file states, also in a changed
    // record and in RINEX 4: its lines count from the start of the week.
    let mut file = NavFile::new(header(V3_04, 'N'));
    file.entries = vec![NavEntry::new(NavItem::Glonass(glonass(
        24,
        12,
        Some(300_600.0),
    )))];
    let text = encode_nav_file(&file)
        .unwrap()
        .replace(" 3.006000000000e+05", " 4.140000000000e+04");
    let mut read = parse_nav_file(&text).unwrap();
    assert_eq!(encode_nav_file(&read).unwrap(), text);
    let NavItem::Glonass(record) = &mut read.entries[0].item else {
        panic!("GLONASS");
    };
    record.clk_bias = 2.0e-5;
    let changed = parse_nav_file(&encode_nav_file(&read).unwrap()).unwrap();
    assert_eq!(changed.entries[0].item, read.entries[0].item);
    let moved = written(&read.entries[0], &header(V4_02, 'N')).unwrap();
    assert_eq!(frame_time(&moved), Some(41_400.0));
}

/// The SBAS frame time counts from the start of the GPS day up to RINEX 2.10 and from
/// the start of the week of the epoch from 2.11 on.
#[test]
fn an_sbas_frame_time_is_written_in_the_unit_of_the_version() {
    let record = |day, hour, time| SbasRecord {
        satellite_id: GnssSatelliteId::new(GnssSystem::Sbas, 20).unwrap(),
        epoch: NavEpoch {
            year: 2020,
            month: 6,
            day,
            hour,
            minute: 0,
            second: 0.0,
        },
        af0_s: 0.0,
        af1_s_s: 0.0,
        message_frame_time_s: Some(time),
        pos_m: [4.0e7, 1.0e7, 0.0],
        vel_m_s: [0.0; 3],
        acc_m_s2: [0.0; 3],
        health: 0.0,
        ura_m: Some(2.0),
        iodn: Some(3.0),
    };
    let cases = [
        (24, 12, 3.0 * DAY_S + 41_400.0, 41_400.0),
        // The time refers to the week of the epoch, so it may lie outside it.
        (21, 0, -30.0, 86_370.0),
        (27, 23, 7.0 * DAY_S + 30.0, 30.0),
    ];
    for (day, hour, of_week, of_day) in cases {
        for stated in [of_week, of_day] {
            let entry = NavEntry::new(NavItem::Sbas(record(day, hour, stated)));
            let read = written(&entry, &header(V2_10, 'H')).expect("2.10");
            assert_eq!(frame_time(&read), Some(of_day));
            for version in [V2_11, V3_04, V4_02] {
                let read = written(&entry, &header(version, 'H')).expect("2.11 and later");
                // On the edge of a week a small number is a second of the week already.
                let kept = if stated == 30.0 { stated } else { of_week };
                assert_eq!(frame_time(&read), Some(kept), "{version} {day} {stated}");
            }
        }
    }

    // A file read as 2.10 whose header is changed to 2.11.
    let mut file = NavFile::new(header(V2_10, 'H'));
    file.entries = vec![NavEntry::new(NavItem::Sbas(record(24, 12, 41_400.0)))];
    let text = encode_nav_file(&file).unwrap();
    let mut read = parse_nav_file(&text).unwrap();
    assert_eq!(encode_nav_file(&read).unwrap(), text);
    read.header.version = V2_11;
    let changed = parse_nav_file(&encode_nav_file(&read).unwrap()).unwrap();
    assert_eq!(frame_time(&changed.entries[0]), Some(300_600.0));
    // One read as 2.11 states a second of the week, wherever that is.
    let text = text.replace("     2.10", "     2.11");
    let mut read = parse_nav_file(&text).unwrap();
    assert_eq!(encode_nav_file(&read).unwrap(), text);
    let NavItem::Sbas(record) = &mut read.entries[0].item else {
        panic!("SBAS");
    };
    record.iodn = Some(4.0);
    let changed = parse_nav_file(&encode_nav_file(&read).unwrap()).unwrap();
    assert_eq!(frame_time(&changed.entries[0]), Some(41_400.0));
}

fn file_of(version: NavVersion, block: &str) -> String {
    let empty = NavFile::new(NavHeader::new(version));
    format!("{}{block}", encode_nav_file(&empty).unwrap())
}

const NAVIC_L1_EPHEMERIS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/rinex_nav_modern/navic.rnx"
));

/// The frames RINEX has from 4.02 on, each with the message its marker names.
fn later_frames() -> Vec<(&'static str, String)> {
    let row = |count: usize| format!("    {}\n", " 1.000000000000e-07".repeat(count));
    let epoch = |count: usize| {
        format!(
            "    2026 01 04 00 00 00{}\n",
            " 1.000000000000e-07".repeat(count)
        )
    };
    let offset = |marker: &str| {
        format!(
            "{marker}\n    2026 01 04 00 00 00 {:<18} {:<18} {:<18}\n{}",
            "IRUT",
            "",
            "UTCIRN",
            row(3)
        )
    };
    let orientation = |marker: &str| {
        format!(
            "{marker}\n{}{}{}{}",
            epoch(3),
            " ".repeat(23),
            " 1.000000000000e-07".repeat(3) + "\n",
            row(4)
        )
    };
    let (_, ephemeris) = NAVIC_L1_EPHEMERIS.split_once("> EPH I10").unwrap();
    vec![
        ("L1NV", format!("> EPH I10{ephemeris}")),
        (
            "L1OC",
            format!("> EPH R26 L1OC\nR26 2026 01 04 00 00 00\n{}", row(4)),
        ),
        (
            "L3OC",
            format!("> EPH R26 L3OC\nR26 2026 01 04 00 00 00\n{}", row(4)),
        ),
        ("L1NV", offset("> STO I10 L1NV")),
        ("LXOC", offset("> STO R26 LXOC")),
        ("L1NV", orientation("> EOP I10 L1NV")),
        ("LXOC", orientation("> EOP R04 LXOC")),
        (
            "L1NV",
            format!(
                "> ION I   L1NV KLOB\n{}{}{}{}",
                epoch(1),
                row(4),
                row(4),
                row(4)
            ),
        ),
        (
            "L1NV",
            format!("> ION I10 L1NV NEQN\n{}{}", epoch(1), row(4).repeat(6)),
        ),
        ("LXOC", format!("> ION R22 LXOC\n{}", epoch(3))),
    ]
}

/// A frame of a message new in RINEX 4.02 is written in 4.02 and refused by name in 4.00
/// and 4.01. A file of 4.00 or 4.01 that has one is read, with a departure, and comes
/// back byte for byte.
#[test]
fn frames_new_in_rinex_4_02_need_it() {
    for (message, block) in later_frames() {
        let text = file_of(V4_02, &block);
        let file = parse_nav_file(&text).unwrap();
        assert_eq!(file.entries.len(), 1, "{block}");
        assert_eq!(file.departures(), Vec::new(), "{block}");
        assert_eq!(encode_nav_file(&file).unwrap(), text);
        let entry = &file.entries[0];
        for version in [V4_00, V4_01] {
            assert_refused(written(entry, &NavHeader::new(version)), message);
            // The text gone, a decoded frame is formatted from its fields.
            if !matches!(entry.item, NavItem::Undecoded(_)) {
                let built = NavEntry::new(entry.item.clone());
                assert_refused(written(&built, &NavHeader::new(version)), message);
                assert!(written(&built, &NavHeader::new(V4_02)).is_ok(), "{block}");
            }

            let text = file_of(version, &block);
            let mut read = parse_nav_file(&text).unwrap();
            assert_eq!(read.entries[0].item, entry.item);
            let departures = read.departures();
            assert_eq!(departures.len(), 1, "{block}");
            assert!(departures[0]
                .error
                .to_string()
                .contains("message of RINEX 4.02"));
            assert_eq!(encode_nav_file(&read).unwrap(), text);
            assert!(read.check_entry(&read.entries[0]).is_ok());
            // The strict readers go on taking the file.
            assert_eq!(
                parse_nav(&text).map(|records| records.len()),
                Ok(0),
                "{block}"
            );
            assert_eq!(parse_glonass(&text).map(|records| records.len()), Ok(0));

            // The file is one of another version once its header says so.
            read.header.version = if version == V4_00 { V4_01 } else { V4_00 };
            assert!(encode_nav_file(&read).is_err(), "{block}");
            read.header.version = V4_02;
            assert_eq!(encode_nav_file(&read).unwrap(), file_of(V4_02, &block));
        }
    }
}

/// An entry built from a NavIC L1 ephemeris or NeQuick-N ionosphere is refused as a read
/// one is.
#[test]
fn entries_built_from_navic_l1_messages_need_rinex_4_02() {
    let source = parse_nav_file(NAVIC_L1_EPHEMERIS).unwrap();
    let ephemeris = source.modern_ephemerides().next().unwrap().unwrap();
    let region = NavicNequickRegion::new([60.0, 0.1, 0.0], [60.0, 100.0], [0.0, 30.0]);
    let epoch = NavEpoch {
        year: 2026,
        month: 1,
        day: 4,
        hour: 0,
        minute: 0,
        second: 0.0,
    };
    let entries = [
        NavEntry::from_modern_ephemeris(&ephemeris).unwrap(),
        NavEntry::from_navic_nequick(&NavicNequick::new(epoch, [region; 3])).unwrap(),
    ];
    for entry in &entries {
        for version in [V4_00, V4_01] {
            assert_refused(written(entry, &NavHeader::new(version)), "L1NV");
        }
        assert!(written(entry, &NavHeader::new(V4_02)).is_ok());
    }
    // The BeiDou civilian messages are in all versions of RINEX 4.
    let beidou = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/rinex_nav_modern/beidou.rnx"
    ));
    for record in parse_nav_file(beidou).unwrap().modern_ephemerides() {
        let entry = NavEntry::from_modern_ephemeris(&record.unwrap()).unwrap();
        for version in [V4_00, V4_01, V4_02] {
            assert!(written(&entry, &NavHeader::new(version)).is_ok());
        }
    }
}

fn klobuchar(system: GnssSystem, token: &str, region_code: Option<f64>) -> IonosphereFrame {
    let four = [1.0e-8, 2.0e-8, 3.0e-8, 4.0e-8];
    IonosphereFrame {
        satellite_id: GnssSatelliteId::new(system, 1).unwrap(),
        message_token: token.to_string(),
        transmission_epoch: NavEpoch {
            year: 2026,
            month: 1,
            day: 4,
            hour: 0,
            minute: 0,
            second: 0.0,
        },
        values: four.iter().chain(&four).copied().map(Some).collect(),
        model: IonosphereModel::Klobuchar {
            coefficients: KlobucharAlphaBeta {
                alpha: four,
                beta: four,
            },
            region_code,
        },
    }
}

/// The region of a QZSS set is the ninth value up to RINEX 4.01 and the subtype of the
/// frame marker from 4.02 on. The writer states it as the version does.
#[test]
fn the_region_of_a_qzss_ionosphere_is_stated_as_the_version_does() {
    let region = |entry: &NavEntry| match &entry.item {
        NavItem::Ionosphere(IonosphereFrame {
            model: IonosphereModel::Klobuchar { region_code, .. },
            values,
            ..
        }) => (*region_code, values.len()),
        other => panic!("{other:?}"),
    };
    for (code, subtype) in [(0.0, "WIDE"), (1.0, "JAPN")] {
        let item = NavItem::Ionosphere(klobuchar(GnssSystem::Qzss, "CNVX", Some(code)));
        let earlier = written(&NavEntry::new(item.clone()), &NavHeader::new(V4_01)).unwrap();
        assert_eq!(earlier.text[0], "> ION J01 CNVX");
        assert_eq!(region(&earlier), (Some(code), 9));
        // A frame read from one version, in the other, and back.
        let later = written(&earlier, &NavHeader::new(V4_02)).unwrap();
        assert_eq!(later.text[0], format!("> ION J01 CNVX {subtype}"));
        assert_eq!(region(&later), (Some(code), 8));
        assert_eq!(later.item, item);
        let back = written(&later, &NavHeader::new(V4_00)).unwrap();
        assert_eq!(back.text, earlier.text);

        // Each way of the other version in a file that is not changed.
        for (version, entry, departure) in [
            (V4_01, &later, "message subtype of RINEX 4.02"),
            (V4_02, &earlier, "region code of RINEX 4.01"),
        ] {
            let text = file_of(version, &format!("{}\n", entry.text.join("\n")));
            let read = parse_nav_file(&text).unwrap();
            assert_eq!(read.entries[0].item, entry.item);
            assert_eq!(read.departures().len(), 1);
            assert!(read.departures()[0].error.to_string().contains(departure));
            assert_eq!(encode_nav_file(&read).unwrap(), text);
        }
    }

    let write = |system, token, code, version| {
        let mut frame = klobuchar(system, token, code);
        frame.values.push(code);
        written(
            &NavEntry::new(NavItem::Ionosphere(frame)),
            &NavHeader::new(version),
        )
    };
    // A code of another system, which its values do not state, contradicts them.
    let gps = NavItem::Ionosphere(klobuchar(GnssSystem::Gps, "LNAV", Some(1.0)));
    assert_refused(
        written(&NavEntry::new(gps), &NavHeader::new(V4_01)),
        "region code",
    );
    // Neither version has a tenth value.
    let mut frame = klobuchar(GnssSystem::Qzss, "CNVX", Some(1.0));
    frame.values.extend([None, Some(1.0)]);
    for version in [V4_01, V4_02] {
        let entry = NavEntry::new(NavItem::Ionosphere(frame.clone()));
        assert_refused(written(&entry, &NavHeader::new(version)), "values");
    }
    // A new frame without a code states none, and only the CNVX frame of QZSS has a
    // subtype. The code 0 says nothing for another system.
    for token in ["CNVX", "LNAV"] {
        let blank = write(GnssSystem::Qzss, token, None, V4_02).unwrap();
        assert_eq!(blank.text[0], format!("> ION J01 {token}"));
        assert_eq!(region(&blank), (None, 8));
    }
    for code in [0.0, 1.0] {
        let area = write(GnssSystem::Qzss, "LNAV", Some(code), V4_02);
        assert_refused(area, "region_code");
        write(GnssSystem::Qzss, "LNAV", Some(code), V4_01).unwrap();
    }
    let gps = write(GnssSystem::Gps, "LNAV", Some(0.0), V4_02).unwrap();
    assert_eq!(
        (gps.text[0].as_str(), region(&gps)),
        ("> ION G01 LNAV", (None, 8))
    );
    for version in [V4_01, V4_02] {
        let area = write(GnssSystem::Gps, "LNAV", Some(1.0), version);
        assert_refused(area, "region_code");
    }
    assert_refused(
        write(GnssSystem::Qzss, "CNVX", Some(2.0), V4_02),
        "region_code",
    );
}

/// A QZSS ionosphere frame without a code is for the wide area up to RINEX 4.01 and states
/// no area in 4.02. A file written as the other version does not change the one to the
/// other.
#[test]
fn a_qzss_ionosphere_without_a_region_keeps_its_meaning_in_another_version() {
    let read = |token, version| {
        let frame = NavItem::Ionosphere(klobuchar(GnssSystem::Qzss, token, None));
        let entry = written(&NavEntry::new(frame), &NavHeader::new(version)).unwrap();
        let file = parse_nav_file(&file_of(version, &format!("{}\n", entry.text.join("\n"))));
        file.unwrap()
    };
    let rewritten = |token, from, to, change: &dyn Fn(&mut NavFile)| {
        let mut file = read(token, from);
        change(&mut file);
        file.header.version = to;
        let checked = file.check_entry(&file.entries[0]);
        let text = encode_nav_file(&file);
        assert_eq!(checked, text.clone().map(|_| ()));
        text.map(|text| parse_nav_file(&text).unwrap().entries[0].clone())
    };
    let as_read = |_: &mut NavFile| {};
    let wide = rewritten("CNVX", V4_01, V4_02, &as_read).unwrap();
    assert_eq!(wide.text[0], "> ION J01 CNVX WIDE");
    assert_refused(rewritten("LNAV", V4_01, V4_02, &as_read), "region_code");
    for token in ["CNVX", "LNAV"] {
        rewritten(token, V4_00, V4_01, &as_read).unwrap();
        for version in [V4_00, V4_01] {
            assert_refused(rewritten(token, V4_02, version, &as_read), "region_code");
            let state_japan = |file: &mut NavFile| {
                let NavItem::Ionosphere(frame) = &mut file.entries[0].item else {
                    panic!("an ionosphere frame");
                };
                let IonosphereModel::Klobuchar { region_code, .. } = &mut frame.model else {
                    panic!("a Klobuchar frame");
                };
                *region_code = Some(1.0);
            };
            let japan = rewritten(token, V4_02, version, &state_japan).unwrap();
            let NavItem::Ionosphere(frame) = &japan.item else {
                panic!("an ionosphere frame");
            };
            assert_eq!(frame.values.get(8), Some(&Some(1.0)));
        }
        // Written from its values in its own version.
        let from_values = |file: &mut NavFile| {
            file.entries[0] = NavEntry::new(file.entries[0].item.clone());
        };
        let same = rewritten(token, V4_02, V4_02, &from_values).unwrap();
        assert_eq!(same.text[0], format!("> ION J01 {token}"));
    }
}

/// The flag word of CNAV and CNAV-2 has a place from RINEX 4.02 on.
#[test]
fn cnav_flags_need_rinex_4_02() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx"
    );
    let source = parse_nav_file(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut messages = 0;
    for mut record in source.keplerian_records() {
        let Some(cnav) = record.cnav.as_mut() else {
            continue;
        };
        messages += 1;
        cnav.flags = Some(5);
        let entry = NavEntry::new(NavItem::Ephemeris(record));
        let read = written(&entry, &NavHeader::new(V4_02)).unwrap();
        assert_eq!(read.item, entry.item);
        for version in [V4_00, V4_01] {
            assert_refused(written(&entry, &NavHeader::new(version)), "cnav.flags");
            assert_refused(written(&read, &NavHeader::new(version)), "cnav.flags");
            let text = file_of(version, &format!("{}\n", read.text.join("\n")));
            let file = parse_nav_file(&text).unwrap();
            assert_eq!(file.departures().len(), 1);
            assert_eq!(encode_nav_file(&file).unwrap(), text);
            assert_eq!(parse_nav(&text).expect("strict"), vec![record]);
        }
        record.cnav.as_mut().unwrap().flags = None;
        let entry = NavEntry::new(NavItem::Ephemeris(record));
        assert!(written(&entry, &NavHeader::new(V4_00)).is_ok());
    }
    assert!(messages > 2, "{messages}");
}

/// A region code is for QZSS: 0, which files of 4.00 and 4.01 state for GPS and BeiDou
/// too, stays, and any other code of another system is refused in every version.
#[test]
fn a_region_code_of_another_system_is_refused() {
    for (system, token) in [
        (GnssSystem::Gps, "LNAV"),
        (GnssSystem::BeiDou, "D1D2"),
        (GnssSystem::Navic, "LNAV"),
    ] {
        for version in [V4_00, V4_01, V4_02] {
            let write = |code| {
                let mut frame = klobuchar(system, token, Some(code));
                frame.values.push(Some(code));
                written(
                    &NavEntry::new(NavItem::Ionosphere(frame)),
                    &NavHeader::new(version),
                )
            };
            assert!(write(0.0).is_ok(), "{system} {version}");
            assert_refused(write(1.0), "region_code");
            assert_refused(write(2.0), "region_code");
            // The code in one of the two places.
            let frame = klobuchar(system, token, Some(1.0));
            let entry = NavEntry::new(NavItem::Ionosphere(frame));
            assert_refused(written(&entry, &NavHeader::new(version)), "region_code");
            let mut frame = klobuchar(system, token, None);
            frame.values.push(Some(1.0));
            let entry = NavEntry::new(NavItem::Ionosphere(frame));
            assert_refused(written(&entry, &NavHeader::new(version)), "region_code");
        }
    }
}

/// The records of the example of a GEO file in RINEX 2.10 (table A18), a Thursday, whose
/// frame times count from the start of the day.
const GEO_FILE_2_10: &str =
    "     2.10           H: GEO NAV MSG DATA                     RINEX VERSION / TYPE
                                                            END OF HEADER
20 00 01 13 14 46 24.0  .209547579288D-07 -.545696821064D-11  .532351280000D+05
     .406131052800D+08  .150625000000D+01  .875000000000D-04  .000000000000D+00
    -.112454290400D+08  .308125000000D+01 -.112500000000D-03  .400000000000D+01
     .781616000000D+05  .959600000000D+01 -.437500000000D-03  .000000000000D+00
20 00 01 13 14 48 00.0  .204890966415D-07 -.545696821064D-11  .533161280000D+05
     .406132503200D+08  .151500000000D+01  .875000000000D-04  .000000000000D+00
    -.112451338400D+08  .307000000000D+01 -.125000000000D-03  .400000000000D+01
     .790812000000D+05  .955600000000D+01 -.437500000000D-03  .000000000000D+00
";

/// An entry read from a file of 2.10 is converted in a file that was read as 2.11. An
/// entry of a 2.11 file that states such a number itself keeps it, with a departure.
#[test]
fn an_sbas_entry_moved_between_read_files_is_converted() {
    let old = parse_nav_file(GEO_FILE_2_10).unwrap();
    assert_eq!(old.departures(), Vec::new());
    assert_eq!(encode_nav_file(&old).unwrap(), GEO_FILE_2_10);
    let of_week = 4.0 * DAY_S + 53_235.128;

    let text = GEO_FILE_2_10
        .replace("     2.10", "     2.11")
        .replace(".532351280000D+05", ".398835128000D+06")
        .replace(".533161280000D+05", ".398916128000D+06");
    let mut newer = parse_nav_file(&text).unwrap();
    assert_eq!(newer.departures(), Vec::new());
    newer.entries.push(old.entries[0].clone());
    let written = encode_nav_file(&newer).unwrap();
    assert!(written.starts_with(&text));
    let read = parse_nav_file(&written).unwrap();
    assert_eq!(frame_time(&read.entries[2]), Some(of_week));
    assert_eq!(read.departures(), Vec::new());
    // Also when the header of that file is changed afterwards.
    newer.header.version = V3_04;
    newer.header.file_type = 'N';
    let read = parse_nav_file(&encode_nav_file(&newer).unwrap()).unwrap();
    assert_eq!(frame_time(&read.entries[2]), Some(of_week));

    // A file of 2.11 with seconds of the day, which its version reads as those of the week.
    let text = GEO_FILE_2_10.replace("     2.10", "     2.11");
    let mut odd = parse_nav_file(&text).unwrap();
    let departures = odd.departures();
    assert_eq!(departures.len(), 2);
    assert!(departures[0]
        .error
        .to_string()
        .contains("message frame time of the day"));
    assert_eq!(encode_nav_file(&odd).unwrap(), text);
    assert_eq!(parse_sbas(&text).map(|records| records.len()), Ok(2));
    // One entry moved in beside its own.
    odd.entries.push(old.entries[1].clone());
    let read = parse_nav_file(&encode_nav_file(&odd).unwrap()).unwrap();
    let times: Vec<_> = read.entries.iter().map(frame_time).collect();
    assert_eq!(
        times,
        [Some(53_235.128), Some(53_316.128), Some(of_week + 81.0)]
    );
}

/// One record of a GEO file with the clock offset `af0` and the frame time `time`.
fn geo_row(epoch: &str, af0: &str, time: f64) -> String {
    let digits = format!("{:.12}", time / 1.0e6);
    let time = format!("{digits:>15}D+06");
    format!(
        "20 {epoch}  {af0}  .000000000000D+00{time}
     .406131052800D+08  .000000000000D+00  .000000000000D+00  .000000000000D+00
    -.112454290400D+08  .000000000000D+00  .000000000000D+00  .400000000000D+01
     .000000000000D+00  .000000000000D+00  .000000000000D+00  .000000000000D+00\n"
    )
}

/// A 2.10 file with a record of Tuesday 2000-01-11 23:58:00 and one of Wednesday 00:02:00.
pub(super) fn geo_file_at_midnight(frame_times: [f64; 2]) -> String {
    let header = GEO_FILE_2_10
        .split_inclusive('\n')
        .take(2)
        .collect::<String>();
    format!(
        "{header}{}{}",
        geo_row("00 01 11 23 58 00.0", ".100000000000D-06", frame_times[0]),
        geo_row("00 01 12 00 02 00.0", ".200000000000D-06", frame_times[1])
    )
}

/// Tuesday 2000-01-11 23:58:00, sent at 23:58:20, and Wednesday 00:02:00, sent at
/// 00:02:10, are equally far from midnight, and RTKLIB takes the one it orders later.
/// Its `decode_seph` (rinex.c) takes the stated number as a second of the week in every
/// version: 86300 s and 130 s are both on the Sunday before, the first of them later.
#[test]
fn the_rtklib_order_takes_the_frame_time_of_a_2_10_file_as_a_second_of_the_week() {
    let sat = GnssSatelliteId::new(GnssSystem::Sbas, 20).unwrap();
    let midnight = crate::astro::time::civil::j2000_seconds(2000, 1, 12, 0, 0, 0.0);
    for (times, rtklib) in [
        ([86_300.0, 130.0], 1.0e-7),
        ([2.0 * DAY_S + 86_300.0, 3.0 * DAY_S + 130.0], 2.0e-7),
    ] {
        let mut store = BroadcastStore::from_nav(&geo_file_at_midnight(times)).unwrap();
        let clock = |store: &BroadcastStore, second: f64| {
            crate::spp::EphemerisSource::position_clock_at_j2000_s(store, sat, midnight + second)
                .unwrap()
                .1
        };
        // The default policy takes the times of the day as what they are.
        assert_eq!(clock(&store, 125.0), 1.0e-7);
        assert_eq!(clock(&store, 135.0), 2.0e-7);
        store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
        assert_eq!(clock(&store, 0.0), rtklib);
        assert_eq!(clock(&store, -10.0), 1.0e-7);
        assert_eq!(clock(&store, 10.0), 2.0e-7);
    }
}

/// The store orders the records of a 2.10 file by the instants their times of the day
/// name. Files of 2.10 that state seconds of the week give the same.
#[test]
fn the_store_reads_a_time_of_the_day_where_the_version_states_one() {
    let header = GEO_FILE_2_10
        .split_inclusive('\n')
        .take(2)
        .collect::<String>();
    // Wednesday 2000-01-12 23:58:00, sent at 23:58:20, and Thursday 00:02:00, sent at
    // 00:02:10, by the second of the day and of the week.
    let file = |times: [f64; 2]| {
        format!(
            "{header}{}{}",
            geo_row("00 01 12 23 58 00.0", ".100000000000D-06", times[0]),
            geo_row("00 01 13 00 02 00.0", ".200000000000D-06", times[1])
        )
    };
    let day = file([86_300.0, 130.0]);
    let week = file([3.0 * DAY_S + 86_300.0, 4.0 * DAY_S + 130.0]);
    let sat = GnssSatelliteId::new(GnssSystem::Sbas, 20).unwrap();
    let midnight = crate::astro::time::civil::j2000_seconds(2000, 1, 13, 0, 0, 0.0);
    for text in [&day, &week, &week.replace("     2.10", "     2.11")] {
        let mut store = BroadcastStore::from_nav(text).unwrap();
        assert_eq!(store.sbas_records().len(), 2, "{text}");
        let clock = |store: &BroadcastStore, second: f64| {
            let (_, clock) = crate::spp::EphemerisSource::position_clock_at_j2000_s(
                store,
                sat,
                midnight + second,
            )
            .unwrap();
            clock
        };
        // The second record is taken from its transmission on.
        assert_eq!(clock(&store, 125.0), 1.0e-7);
        assert_eq!(clock(&store, 135.0), 2.0e-7);
        store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
        assert_eq!(clock(&store, 100.0), 2.0e-7);
    }
    let stated: Vec<_> = BroadcastStore::from_nav(&day)
        .unwrap()
        .sbas_records()
        .iter()
        .map(|record| record.message_frame_time_s)
        .collect();
    assert_eq!(stated, [Some(86_300.0), Some(130.0)]);
}
