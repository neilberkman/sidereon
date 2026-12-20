use sidereon_core::nmea::{
    self, Gns, GnsMode, Gst, Hdt, NmeaBody, NmeaChecksumState, NmeaCoordinate, NmeaError,
    NmeaMessageBody, NmeaParseOptions, NmeaTalker, NmeaTime, ProprietarySentence, RmcStatus, Rot,
    Ths, ThsMode, Vtg, WarningKind,
};
use sidereon_core::GnssSystem;

#[test]
fn nmea_integration_groups_mixed_epoch() {
    let log = nmea::parse_nmea_str(
        "$GPRMC,123520,A,4807.038,N,01131.000,E,22.4,84.4,230394,3.1,W,A,S*72\n\
         $GNGSA,A,3,01,02,03,04,,,,,,,,,1.5,0.9,1.2,1*3B\n\
         $GPGSV,1,1,01,01,45,083,42,1*58\n\
         $GPGGA,123521,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*4C\n",
    );
    assert!(log.diagnostics.skips.is_empty(), "{:?}", log.diagnostics);
    assert!(matches!(log.value.sentences[0].body, NmeaBody::Rmc(_)));

    let epochs = nmea::group_epochs(&log.value);
    assert_eq!(epochs.len(), 2);
    assert_eq!(epochs[0].time_of_day.unwrap().second, 20);
    assert_eq!(epochs[0].date.unwrap().year, 1994);
    assert_eq!(epochs[0].gsa.len(), 1);
    assert_eq!(epochs[0].gsv[0].satellites.len(), 1);
    assert_eq!(epochs[1].time_of_day.unwrap().second, 21);
}

#[test]
fn gpsd_325_fixture_fields_match_reference() {
    let text = include_str!("fixtures/nmea/gpsd_325_excerpt.nmea");
    let parsed = nmea::parse_messages_str(text);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    assert_eq!(parsed.value.messages.len(), 18);

    // beidou-bd.log line 58: gpsd 3.25 .chk gives lat=31.247950000, lon=121.587438333,
    // altMSL=156.9000, geoidSep=8.300, hdop=1.30, uSat=5.
    let NmeaMessageBody::Gns(ref gns) = parsed.value.messages[0].body else {
        panic!("expected GNS");
    };
    assert_eq!(parsed.value.messages[0].talker, Some(NmeaTalker::Combined));
    assert_eq!(
        parsed.value.messages[0].checksum,
        NmeaChecksumState::Valid(0x52)
    );
    assert_eq!(gns.time, Some(NmeaTime::parse("074155.799").unwrap()));
    assert!((gns.latitude.unwrap().degrees_f64() - 31.247_950_000).abs() < 1.0e-9);
    assert!((gns.longitude.unwrap().degrees_f64() - 121.587_438_333_333_34).abs() < 1.0e-9);
    assert_eq!(
        gns.mode_indicator,
        vec![
            GnsMode::Autonomous,
            GnsMode::NoFix,
            GnsMode::NoFix,
            GnsMode::Autonomous,
        ]
    );
    assert_eq!(
        gns.mode_for_system(GnssSystem::Gps),
        Some(GnsMode::Autonomous)
    );
    assert_eq!(
        gns.mode_for_system(GnssSystem::Glonass),
        Some(GnsMode::NoFix)
    );
    assert_eq!(
        gns.mode_for_system(GnssSystem::Galileo),
        Some(GnsMode::NoFix)
    );
    assert_eq!(
        gns.mode_for_system(GnssSystem::BeiDou),
        Some(GnsMode::Autonomous)
    );
    assert_eq!(gns.mode_for_system(GnssSystem::Qzss), None);
    assert_eq!(gns.satellites_used, Some(5));
    assert_eq!(gns.hdop, Some(1.3));
    assert_eq!(gns.altitude_msl_m, Some(156.9));
    assert_eq!(gns.geoid_separation_m, Some(8.3));
    assert_eq!(gns.differential_age_s, None);
    assert_eq!(gns.differential_station_id, Some(0));
    assert_eq!(gns.navigational_status, None);

    // furuno_gl_ga.log line 10: 3-char mode NDD + NMEA 4.10 nav status 'V'.
    let NmeaMessageBody::Gns(ref furuno_gns) = parsed.value.messages[2].body else {
        panic!("expected GNS");
    };
    assert_eq!(
        furuno_gns.mode_indicator,
        vec![GnsMode::NoFix, GnsMode::Differential, GnsMode::Differential]
    );
    assert_eq!(furuno_gns.satellites_used, Some(11));
    assert_eq!(furuno_gns.altitude_msl_m, Some(168.9));
    assert_eq!(furuno_gns.geoid_separation_m, Some(39.5));
    assert_eq!(furuno_gns.navigational_status, Some('V'));

    // hemi.log line 742: gpsd 3.25 .chk gives {"class":"ATT","heading":274.070}.
    let NmeaMessageBody::Hdt(ref hdt) = parsed.value.messages[3].body else {
        panic!("expected HDT");
    };
    assert_eq!(hdt.heading_true_deg, Some(274.07));
    assert_eq!(
        parsed.value.messages[3].checksum,
        NmeaChecksumState::Valid(0x03)
    );

    // hemi.log line 3: $GPHDT,,T*1B (no heading fix).
    let NmeaMessageBody::Hdt(ref empty_hdt) = parsed.value.messages[4].body else {
        panic!("expected empty HDT");
    };
    assert_eq!(empty_hdt.heading_true_deg, None);

    // saab-r4.log lines 15..16: $HEHDT,4.0,T*2B and $HEROT,0.0,A*2B.
    assert_eq!(
        parsed.value.messages[5].talker,
        Some(NmeaTalker::Other(*b"HE"))
    );
    let NmeaMessageBody::Hdt(ref hehdt) = parsed.value.messages[5].body else {
        panic!("expected HEHDT");
    };
    assert_eq!(hehdt.heading_true_deg, Some(4.0));
    let NmeaMessageBody::Rot(ref herot) = parsed.value.messages[6].body else {
        panic!("expected HEROT");
    };
    assert_eq!(herot.rate_of_turn_deg_min, Some(0.0));
    assert_eq!(herot.status, Some(RmcStatus::Valid));

    // pypilot.log lines 8 & 20: gpsd 3.25 .chk gives rot=0.013 and -0.007.
    let NmeaMessageBody::Rot(ref rot_pos) = parsed.value.messages[7].body else {
        panic!("expected APROT");
    };
    assert_eq!(rot_pos.rate_of_turn_deg_min, Some(0.013));
    assert_eq!(rot_pos.status, Some(RmcStatus::Valid));
    let NmeaMessageBody::Rot(ref rot_neg) = parsed.value.messages[8].body else {
        panic!("expected APROT");
    };
    assert_eq!(rot_neg.rate_of_turn_deg_min, Some(-0.007));
    assert_eq!(rot_neg.status, Some(RmcStatus::Valid));

    // skytraq-PX1172RH_DS.log lines 25..26: $GNTHS,244.28,A*11 & $GNHDT,244.28,T*13.
    let NmeaMessageBody::Ths(ref ths) = parsed.value.messages[9].body else {
        panic!("expected GNTHS");
    };
    assert_eq!(ths.heading_true_deg, Some(244.28));
    assert_eq!(ths.mode, Some(ThsMode::Autonomous));
    let NmeaMessageBody::Hdt(ref gnhdt) = parsed.value.messages[10].body else {
        panic!("expected GNHDT");
    };
    assert_eq!(gnhdt.heading_true_deg, Some(244.28));

    // gr8013-w.log line 21: gpsd 3.25 .chk gives rms=46.0, lat=4.7, lon=1.9, alt=5.3.
    let NmeaMessageBody::Gst(ref gst) = parsed.value.messages[11].body else {
        panic!("expected GNGST");
    };
    assert_eq!(gst.time, Some(NmeaTime::parse("181141.00").unwrap()));
    assert_eq!(gst.rms_range_residual_m, Some(46.0));
    assert_eq!(gst.semi_major_error_m, None);
    assert_eq!(gst.latitude_sigma_m, Some(4.7));
    assert_eq!(gst.longitude_sigma_m, Some(1.9));
    assert_eq!(gst.altitude_sigma_m, Some(5.3));

    // bn-9015.log line 55: gpsd 3.25 .chk gives track=22.1, speed=0.9 kn (0.463 m/s).
    let NmeaMessageBody::Vtg(ref vtg) = parsed.value.messages[12].body else {
        panic!("expected GPVTG");
    };
    assert_eq!(vtg.course_true_deg, Some(22.1));
    assert_eq!(vtg.course_magnetic_deg, None);
    assert_eq!(vtg.speed_kn, Some(0.9));
    assert_eq!(vtg.speed_kmh, Some(1.8));
    assert_eq!(vtg.faa_mode, Some('A'));

    // Proprietary passthrough sentences ($PSRFEPE, $PSRF151, $PSTI).
    let NmeaMessageBody::Proprietary(ref psrfepe) = parsed.value.messages[14].body else {
        panic!("expected PSRFEPE");
    };
    assert_eq!(parsed.value.messages[14].talker, None);
    assert_eq!(psrfepe.talker, "PSRFEPE");
    assert_eq!(psrfepe.manufacturer_id(), Some("SRF"));
    assert_eq!(psrfepe.sentence_code(), "EPE");
    assert_eq!(psrfepe.fields.len(), 7);
    assert_eq!(psrfepe.fields[0], "074155.799");
    assert_eq!(psrfepe.fields[6], "180.0");
    assert_eq!(psrfepe.checksum, NmeaChecksumState::Valid(0x16));

    let NmeaMessageBody::Proprietary(ref psti) = parsed.value.messages[16].body else {
        panic!("expected PSTI");
    };
    assert_eq!(psti.talker, "PSTI");
    assert_eq!(psti.manufacturer_id(), Some("STI"));
    assert_eq!(psti.sentence_code(), "");
    assert_eq!(psti.fields[0], "035");
    assert_eq!(psti.fields[9], "244.65");
    assert_eq!(psti.checksum, NmeaChecksumState::Valid(0x19));
}

#[test]
fn receiver_manual_sentences_decode_and_round_trip() {
    // Source: NMEA 0183 v4.11 6-character GNS mode indicator (GPS, GLONASS,
    // Galileo, BeiDou, QZSS, NavIC) extending u-blox ZED-F9P GNS.
    let nmea411_gns =
        "$GNGNS,103600.01,5114.51176,N,00012.29380,W,ANNNNN,07,1.18,111.5,45.6,,,V*00\r\n";
    let parsed = nmea::parse_message(nmea411_gns).unwrap();
    let NmeaMessageBody::Gns(ref gns) = parsed.value.body else {
        panic!("expected GNS");
    };
    assert_eq!(gns.mode_indicator.len(), 6);
    assert_eq!(
        gns.mode_for_system(GnssSystem::Gps),
        Some(GnsMode::Autonomous)
    );
    assert_eq!(gns.mode_for_system(GnssSystem::Qzss), Some(GnsMode::NoFix));
    assert_eq!(gns.mode_for_system(GnssSystem::Navic), Some(GnsMode::NoFix));
    assert_eq!(
        nmea::write_gns(NmeaTalker::Combined, gns).unwrap(),
        nmea411_gns
    );

    // Source: u-blox ZED-F9P Interface Description (UBX-18010854), GNS & PUBX,00 examples.
    let f9p_gns = "$GNGNS,103600.01,5114.51176,N,00012.29380,W,ANNN,07,1.18,111.5,45.6,,,V*00\r\n";
    let parsed = nmea::parse_message(f9p_gns).unwrap();
    let NmeaMessageBody::Gns(ref gns) = parsed.value.body else {
        panic!("expected GNS");
    };
    assert_eq!(gns.time, Some(NmeaTime::parse("103600.01").unwrap()));
    assert_eq!(gns.mode_indicator.len(), 4);
    assert_eq!(gns.satellites_used, Some(7));
    assert_eq!(gns.hdop, Some(1.18));
    assert_eq!(gns.altitude_msl_m, Some(111.5));
    assert_eq!(gns.geoid_separation_m, Some(45.6));
    assert_eq!(gns.navigational_status, Some('V'));
    assert_eq!(nmea::write_gns(NmeaTalker::Combined, gns).unwrap(), f9p_gns);

    let f9p_pubx = "$PUBX,00,081350.00,4717.113210,N,00833.915187,E,546.589,G3,2.1,2.0,0.007,77.52,0.007,,0.92,1.19,0.77,9,0,0*5F\r\n";
    let parsed = nmea::parse_message(f9p_pubx).unwrap();
    let NmeaMessageBody::Proprietary(ref pubx) = parsed.value.body else {
        panic!("expected PUBX");
    };
    assert_eq!(pubx.talker, "PUBX");
    assert_eq!(pubx.manufacturer_id(), Some("UBX"));
    assert_eq!(pubx.fields.len(), 20);
    assert_eq!(pubx.fields[0], "00");
    assert_eq!(pubx.fields[7], "G3");
    assert_eq!(pubx.checksum, NmeaChecksumState::Valid(0x5F));
    assert_eq!(nmea::write_proprietary(pubx).unwrap(), f9p_pubx);

    // Source: Trimble NMEA-0183 / u-blox ZED-F9P (UBX-18010854) GST example.
    let manual_gst = "$GPGST,172814.0,0.006,0.023,0.020,273.6,0.023,0.020,0.031*6A\r\n";
    let parsed = nmea::parse_message(manual_gst).unwrap();
    let NmeaMessageBody::Gst(ref gst) = parsed.value.body else {
        panic!("expected GST");
    };
    assert_eq!(gst.time, Some(NmeaTime::parse("172814.0").unwrap()));
    assert_eq!(gst.rms_range_residual_m, Some(0.006));
    assert_eq!(gst.semi_major_error_m, Some(0.023));
    assert_eq!(gst.semi_minor_error_m, Some(0.020));
    assert_eq!(gst.orientation_deg, Some(273.6));
    assert_eq!(gst.latitude_sigma_m, Some(0.023));
    assert_eq!(gst.longitude_sigma_m, Some(0.020));
    assert_eq!(gst.altitude_sigma_m, Some(0.031));
    let written_gst = nmea::write_gst(NmeaTalker::System(GnssSystem::Gps), gst).unwrap();
    let reparsed_gst = nmea::parse_message(&written_gst).unwrap();
    assert_eq!(reparsed_gst.value.body, NmeaMessageBody::Gst(gst.clone()));

    // Source: u-blox ZED-F9P Interface Description (UBX-18010854), THS sentence.
    let f9p_ths = "$GPTHS,77.52,E*34\r\n";
    let parsed = nmea::parse_message(f9p_ths).unwrap();
    let NmeaMessageBody::Ths(ref ths) = parsed.value.body else {
        panic!("expected THS");
    };
    assert_eq!(ths.heading_true_deg, Some(77.52));
    assert_eq!(ths.mode, Some(ThsMode::Estimated));
    assert_eq!(
        nmea::write_ths(NmeaTalker::System(GnssSystem::Gps), ths).unwrap(),
        f9p_ths
    );

    // Source: NovAtel OEM7 / NMEA 0183 v4.11 HDT & VTG examples.
    let novatel_hdt = "$GPHDT,123.45,T*04\r\n";
    let parsed = nmea::parse_message(novatel_hdt).unwrap();
    let NmeaMessageBody::Hdt(ref hdt) = parsed.value.body else {
        panic!("expected HDT");
    };
    assert_eq!(hdt.heading_true_deg, Some(123.45));
    assert_eq!(
        nmea::write_hdt(NmeaTalker::System(GnssSystem::Gps), hdt).unwrap(),
        novatel_hdt
    );

    let vtg_line = "$GPVTG,140.88,T,,M,8.04,N,14.89,K,D*05\r\n";
    let parsed = nmea::parse_message(vtg_line).unwrap();
    let NmeaMessageBody::Vtg(ref vtg) = parsed.value.body else {
        panic!("expected VTG");
    };
    assert_eq!(vtg.course_true_deg, Some(140.88));
    assert_eq!(vtg.course_magnetic_deg, None);
    assert_eq!(vtg.speed_kn, Some(8.04));
    assert_eq!(vtg.speed_kmh, Some(14.89));
    assert_eq!(vtg.faa_mode, Some('D'));
    assert_eq!(
        nmea::write_vtg(NmeaTalker::System(GnssSystem::Gps), vtg).unwrap(),
        vtg_line
    );
}

#[test]
fn gns_accepts_mode_indicator_of_any_length_and_round_trips() {
    let mut gns = Gns::new();
    gns.time = Some(NmeaTime::parse("120000.50").unwrap());
    gns.latitude = Some(NmeaCoordinate::parse("4807.038", "N", true).unwrap());
    gns.longitude = Some(NmeaCoordinate::parse("01131.000", "E", false).unwrap());
    gns.mode_indicator = vec![
        GnsMode::RtkFixed,
        GnsMode::RtkFloat,
        GnsMode::Differential,
        GnsMode::Autonomous,
        GnsMode::Precise,
        GnsMode::Estimated,
        GnsMode::Manual,
        GnsMode::Simulator,
        GnsMode::NoFix,
    ];
    gns.satellites_used = Some(42);
    gns.hdop = Some(0.65);
    gns.altitude_msl_m = Some(512.25);
    gns.geoid_separation_m = Some(46.9);
    gns.differential_age_s = Some(1.5);
    gns.differential_station_id = Some(138);
    gns.navigational_status = Some('S');

    let encoded = nmea::write_gns(NmeaTalker::Combined, &gns).unwrap();
    let decoded = nmea::parse_message(&encoded).unwrap();
    assert!(decoded.diagnostics.is_empty());
    assert_eq!(decoded.value.body, NmeaMessageBody::Gns(gns));
}

#[test]
fn proprietary_missing_checksum_and_strictness_rules() {
    // Missing checksum on proprietary sentence: accepted with warning and Missing state.
    let parsed = nmea::parse_message("$PUBX,00").unwrap();
    assert_eq!(parsed.diagnostics.warnings.len(), 1);
    assert_eq!(
        parsed.diagnostics.warnings[0].kind,
        WarningKind::MissingMetadata
    );
    let NmeaMessageBody::Proprietary(ref prop) = parsed.value.body else {
        panic!("expected proprietary");
    };
    assert_eq!(prop.checksum, NmeaChecksumState::Missing { computed: 0x33 });
    assert_eq!(nmea::write_proprietary(prop).unwrap(), "$PUBX,00\r\n");

    // require_checksum rejects checksumless sentences.
    let err = nmea::parse_message_with_options(
        "$PUBX,00",
        NmeaParseOptions::new().with_require_checksum(true),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        NmeaError::NotFramed {
            reason: "missing checksum"
        }
    ));

    // allow_proprietary: false rejects $P with NmeaError::Proprietary.
    let err = nmea::parse_message_with_options(
        "$PUBX,00*33",
        NmeaParseOptions::new().with_proprietary(false),
    )
    .unwrap_err();
    assert!(matches!(err, NmeaError::Proprietary { ref address } if address == "PUBX"));

    // Legacy parse_sentence keeps 4.6.0 rejection of $P and extended sentences.
    assert!(matches!(
        nmea::parse_sentence("$PUBX,00*33"),
        Err(NmeaError::Proprietary { .. })
    ));
    assert!(matches!(
        nmea::parse_sentence("$GPHDT,274.07,T*03"),
        Err(NmeaError::UnsupportedType { .. })
    ));

    // Corrupted checksum rejected before payload decoding on extended & proprietary types.
    assert!(matches!(
        nmea::parse_message("$GPHDT,274.07,T*00"),
        Err(NmeaError::ChecksumMismatch {
            computed: 0x03,
            stated: 0x00,
        })
    ));
    assert!(matches!(
        nmea::parse_message("$PUBX,00*34"),
        Err(NmeaError::ChecksumMismatch {
            computed: 0x33,
            stated: 0x34,
        })
    ));

    // Out-of-range headings, bad units, and non-finite writer inputs are rejected.
    let bad_hdt = "$GPHDT,361.0,T*31";
    assert!(matches!(
        nmea::parse_message(bad_hdt),
        Err(NmeaError::MalformedField(_))
    ));
    assert!(Hdt::new(Some(-0.1)).is_err());
    assert!(Hdt::new(Some(f64::NAN)).is_err());
    assert!(Ths::new(Some(360.5), Some(ThsMode::Autonomous)).is_err());
    assert!(Rot::new(Some(f64::INFINITY), Some(RmcStatus::Valid)).is_err());
    assert!(nmea::write_vtg(
        NmeaTalker::Combined,
        &Vtg {
            course_true_deg: Some(f64::NAN),
            course_magnetic_deg: None,
            speed_kn: None,
            speed_kmh: None,
            faa_mode: None,
        }
    )
    .is_err());
    assert!(nmea::write_gst(
        NmeaTalker::Combined,
        &Gst {
            time: None,
            rms_range_residual_m: Some(f64::INFINITY),
            semi_major_error_m: None,
            semi_minor_error_m: None,
            orientation_deg: None,
            latitude_sigma_m: None,
            longitude_sigma_m: None,
            altitude_sigma_m: None,
        }
    )
    .is_err());
    let mut bad_prop = ProprietarySentence::new("PUBX", vec!["00".to_string()]).unwrap();
    bad_prop.checksum = NmeaChecksumState::Valid(0x00);
    assert!(matches!(
        nmea::write_proprietary(&bad_prop),
        Err(NmeaError::ChecksumMismatch {
            computed: 0x33,
            stated: 0x00
        })
    ));
}

#[test]
fn standard_writers_reject_proprietary_p_and_lowercase_talkers() {
    let gns = Gns::new();
    let hdt = Hdt::new(Some(123.45)).unwrap();
    let ths = Ths::new(Some(123.45), Some(ThsMode::Autonomous)).unwrap();
    let rot = Rot::new(Some(1.5), Some(RmcStatus::Valid)).unwrap();
    let vtg = Vtg {
        course_true_deg: Some(90.0),
        course_magnetic_deg: None,
        speed_kn: Some(5.0),
        speed_kmh: Some(9.26),
        faa_mode: Some('A'),
    };
    let gst = Gst {
        time: None,
        rms_range_residual_m: Some(1.0),
        semi_major_error_m: None,
        semi_minor_error_m: None,
        orientation_deg: None,
        latitude_sigma_m: Some(0.5),
        longitude_sigma_m: Some(0.5),
        altitude_sigma_m: Some(1.0),
    };

    for bad_talker in [
        NmeaTalker::Other(*b"PA"),
        NmeaTalker::Other(*b"P0"),
        NmeaTalker::Other(*b"gp"),
        NmeaTalker::Other(*b"G!"),
    ] {
        assert!(matches!(
            nmea::write_gns(bad_talker, &gns),
            Err(NmeaError::InvalidInput {
                field: "talker",
                ..
            })
        ));
        assert!(matches!(
            nmea::write_hdt(bad_talker, &hdt),
            Err(NmeaError::InvalidInput {
                field: "talker",
                ..
            })
        ));
        assert!(matches!(
            nmea::write_ths(bad_talker, &ths),
            Err(NmeaError::InvalidInput {
                field: "talker",
                ..
            })
        ));
        assert!(matches!(
            nmea::write_rot(bad_talker, &rot),
            Err(NmeaError::InvalidInput {
                field: "talker",
                ..
            })
        ));
        assert!(matches!(
            nmea::write_vtg(bad_talker, &vtg),
            Err(NmeaError::InvalidInput {
                field: "talker",
                ..
            })
        ));
        assert!(matches!(
            nmea::write_gst(bad_talker, &gst),
            Err(NmeaError::InvalidInput {
                field: "talker",
                ..
            })
        ));
    }

    // Non-'P' uppercase alphanumeric talker still writes and decodes back as HDT (not Proprietary).
    let he_line = nmea::write_hdt(NmeaTalker::Other(*b"HE"), &hdt).unwrap();
    let parsed = nmea::parse_message(&he_line).unwrap();
    assert_eq!(parsed.value.talker, Some(NmeaTalker::Other(*b"HE")));
    assert_eq!(parsed.value.body, NmeaMessageBody::Hdt(hdt));
}
