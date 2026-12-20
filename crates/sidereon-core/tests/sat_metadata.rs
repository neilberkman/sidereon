#![cfg(sidereon_repo_tests)]

//! IGS satellite metadata SINEX: the public file, other public sources that
//! state the same facts, and the typed errors of the strict reader.
//!
//! Fixture provenance:
//! `fixtures/sat_metadata/igs_satellite_metadata.snx`
//! Source URL: `https://files.igs.org/pub/station/general/igs_satellite_metadata.snx`
//! Retrieval date: 2026-12-18 (server `Last-Modified` 2026-12-11 15:30:07 GMT)
//! Release 2448, created `26:345:52596` by DLR, 280153 bytes.
//! SHA-256: `d1ada57f40aac6720682e3ffa0a1b7e09752091801b18ac418f59074a699a45e`
//! Product license: public IGS product, attribution to IGS; no SPDX license
//! stated in the file.
//! The file is kept whole, byte for byte, with its CRLF line terminators.
//!
//! No reference implementation reads this format, so the expected values are
//! of four kinds: rows quoted from the file itself; rows the format
//! description (Steigenberger and Montenbruck 2024, doi:10.57677/metadata-sinex,
//! version 1.10) prints as examples; counts and tables that
//! `fixtures-generators/sat_metadata_expected.py`, which shares no code with
//! the crate, prints for the file; and facts other fixtures of this repository
//! state independently: the IGS ANTEX excerpt
//! `fixtures/antex/igs20_pasa_scoa_gps.atx`, the CelesTrak `gps-ops` sample and
//! the NAVCEN status sample under `fixtures/constellation/`, and this crate's
//! GLONASS slot-to-channel table.
//!
//! Generator command, from `crates/sidereon-core`:
//! `python3 fixtures-generators/sat_metadata_expected.py tests/fixtures/sat_metadata/igs_satellite_metadata.snx`

use sha2::{Digest, Sha256};
use sidereon_core::astro::omm;
use sidereon_core::astro::passes::UtcInstant;
use sidereon_core::constellation::{
    self, dated_records, from_sat_metadata_at, glonass_fdma_channel, merge_sat_metadata_at,
};
use sidereon_core::sat_metadata::{
    MetadataEpoch, PrnReassignment, SatMetadataError, SatelliteMetadata, Svn, Technique,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

const SNX: &[u8] = include_bytes!("fixtures/sat_metadata/igs_satellite_metadata.snx");
const SNX_SHA256: &str = "d1ada57f40aac6720682e3ffa0a1b7e09752091801b18ac418f59074a699a45e";
const ANTEX_GPS: &str = include_str!("fixtures/antex/igs20_pasa_scoa_gps.atx");
const GPS_OPS_JSON: &str = include_str!("fixtures/constellation/gps_ops_sample.json");
const NAVCEN_HTML: &[u8] = include_bytes!("fixtures/constellation/navcen_gps_sample.html");

const HEADER: &str = "%=SNX 2.02 DLR 26:345:52596 DLR 78:053:00000 00:000:00000 P 00000 0";

// Rows of the public file, used as the well-formed starting point of each
// malformed row below.
const IDENTIFIER_ROW: &str =
    " G074 2018-109A  43873 GPS-IIIA        Launched 2018-12-23; NAVSTAR 77";
const PLANE_ROW: &str = " G074 2018:357:00000 0000:000:00000 6 F4     [PL01] March 1, 2023";
const PRN_ROW: &str = " G074 2019:294:00000 0000:000:00000 G04 ";
const CHANNEL_ROW: &str = " R802 2016:328:00000 0000:000:00000  -2 [Const_161123.glo]";
const MASS_ROW: &str = " G074 2018:357:00000 0000:000:00000  2161.000 GPS-III; [MA27]";
const COM_ROW: &str =
    " E101 2011:294:00000 0000:000:00000   -1.2058   -0.6290    0.5534 GAL-1; [CM12]";
const ECCENTRICITY_ROW: &str =
    " E101 GALILEO-1            P   -1.2060   -0.6290    0.5530 GAL-1; [EG04]";
const TX_POWER_ROW: &str = " G074 2018:357:00000 0000:000:00000  300  GPS-III; guess";

fn snx_text() -> &'static str {
    std::str::from_utf8(SNX).expect("the public file is ASCII")
}

fn public_file() -> SatelliteMetadata {
    SatelliteMetadata::parse(snx_text()).expect("the public file reads")
}

fn svn(text: &str) -> Svn {
    text.parse().expect("SVN")
}

fn prn(text: &str) -> GnssSatelliteId {
    text.parse().expect("PRN")
}

fn epoch(text: &str) -> MetadataEpoch {
    text.parse().expect("epoch")
}

/// A file of the header line, the given lines and the footer line.
fn snx(lines: &[&str]) -> String {
    let mut text = String::from(HEADER);
    text.push('\n');
    for line in lines {
        text.push_str(line);
        text.push('\n');
    }
    text.push_str("%ENDSNX\n");
    text
}

/// A file with one block: its title on line 2 and its rows from line 3.
fn one_block(name: &str, rows: &[&str]) -> String {
    let title = format!("+{name}");
    let end = format!("-{name}");
    let mut lines = vec![title.as_str()];
    lines.extend_from_slice(rows);
    lines.push(end.as_str());
    snx(&lines)
}

fn error(text: &str) -> SatMetadataError {
    SatelliteMetadata::parse(text).expect_err("the text must not read")
}

/// The line, block and field of the `InvalidField` a one-row block returns.
fn field_error(name: &str, row: &str) -> (usize, &'static str, &'static str) {
    match error(&one_block(name, &[row])) {
        SatMetadataError::InvalidField {
            line, block, field, ..
        } => (line, block, field),
        other => panic!("expected InvalidField for {row:?}, got {other:?}"),
    }
}

// ── The public file ──────────────────────────────────────────────────────────

#[test]
fn fixture_is_the_pinned_public_file() {
    assert_eq!(SNX.len(), 280_153);
    assert_eq!(format!("{:x}", Sha256::digest(SNX)), SNX_SHA256);
}

#[test]
fn public_file_reads_with_every_row() {
    let metadata = public_file();

    let header = metadata.header();
    assert_eq!(header.version, "2.02");
    assert_eq!(header.file_agency, "DLR");
    assert_eq!(header.data_agency, "DLR");
    assert_eq!(header.created, Some(epoch("2026:345:52596")));
    assert_eq!(header.data_start, Some(epoch("1978:053:00000")));
    assert_eq!(header.data_end, None);
    assert_eq!(header.line, HEADER);

    // Rows of each block and satellites of each constellation, from
    // `fixtures-generators/sat_metadata_expected.py`.
    assert_eq!(metadata.identifiers().len(), 297);
    assert_eq!(metadata.orbital_slots().len(), 262);
    assert_eq!(metadata.prn_assignments().len(), 409);
    assert_eq!(metadata.frequency_channels().len(), 158);
    assert_eq!(metadata.masses().len(), 514);
    assert_eq!(metadata.centers_of_mass().len(), 508);
    assert_eq!(metadata.eccentricities().len(), 442);
    assert_eq!(metadata.transmit_powers().len(), 232);

    let per_system = |system: GnssSystem| {
        metadata
            .identifiers()
            .iter()
            .filter(|row| row.svn.system() == system)
            .count()
    };
    assert_eq!(per_system(GnssSystem::Gps), 80);
    assert_eq!(per_system(GnssSystem::Glonass), 103);
    assert_eq!(per_system(GnssSystem::Galileo), 36);
    assert_eq!(per_system(GnssSystem::BeiDou), 60);
    assert_eq!(per_system(GnssSystem::Qzss), 7);
    assert_eq!(per_system(GnssSystem::Navic), 11);

    assert!(metadata.frequency_channels().iter().all(|row| {
        row.svn.system() == GnssSystem::Glonass && (-7..=24).contains(&row.channel)
    }));
    assert!(metadata
        .eccentricities()
        .iter()
        .all(|row| matches!(row.technique, Technique::Gnss | Technique::Slr)));
}

#[test]
fn public_file_keeps_the_blocks_it_does_not_model() {
    let metadata = public_file();
    let lines: Vec<&str> = snx_text().lines().collect();

    let names: Vec<(&str, usize, usize)> = metadata
        .other_blocks()
        .iter()
        .map(|block| (block.name.as_str(), block.line, block.lines.len()))
        .collect();
    assert_eq!(
        names,
        vec![("FILE/REFERENCE", 4, 12), ("FILE/COMMENT", 21, 954)]
    );
    for block in metadata.other_blocks() {
        // `block.line` is one-based, so it is also the zero-based index of the
        // line after the title.
        let kept: Vec<&str> = block.lines.iter().map(String::as_str).collect();
        assert_eq!(kept, lines[block.line..block.line + block.lines.len()]);
        assert_eq!(block.title, lines[block.line - 1]);
        assert_eq!(block.title.trim_end(), format!("+{}", block.name));
    }
    assert_eq!(
        metadata.other_blocks()[0].lines[0],
        " DESCRIPTION        IGS satellite meta data of GNSS satellites, release 2448"
    );
}

#[test]
fn line_terminators_do_not_change_what_is_read() {
    let lf = snx_text().replace("\r\n", "\n");
    assert_ne!(lf, snx_text());
    assert_eq!(
        SatelliteMetadata::parse(&lf).expect("LF text reads"),
        public_file()
    );
}

#[test]
fn gps_identifiers_and_dated_values() {
    let metadata = public_file();

    //  G074 2018-109A  43873 GPS-IIIA        Launched 2018-12-23; NAVSTAR 77
    //  G074 2019:009:00000 2019:194:00000 G04
    //  G074 2019:294:00000 0000:000:00000 G04
    //  G074 2018:357:00000 0000:000:00000  2161.000 GPS-III; [MA27]
    //  G074 2018:357:00000 0000:000:00000  300  GPS-III; guess
    //  G074 2018:357:00000 0000:000:00000 6 F4     [PL01] March 1, 2023
    let g074 = svn("G074");
    assert_eq!(metadata.cospar_id(g074), Some("2018-109A"));
    assert_eq!(metadata.norad_id(g074), Some(43873));
    assert_eq!(metadata.block(g074), Some("GPS-IIIA"));
    assert_eq!(metadata.svn_for_norad_id(43873), Some(g074));
    assert_eq!(metadata.svn_for_cospar_id("2018-109A"), Some(g074));
    assert_eq!(metadata.launch_date(g074), Some(epoch("2018:357:00000")));
    assert_eq!(
        metadata.launch_date(g074).map(MetadataEpoch::calendar_date),
        Some((2018, 12, 23))
    );
    assert_eq!(metadata.decommission_epoch(g074), None);
    assert_eq!(metadata.prn_at(g074, epoch("2019:008:86399")), None);
    assert_eq!(
        metadata.prn_at(g074, epoch("2019:100:00000")),
        Some(prn("G04"))
    );
    assert_eq!(metadata.prn_at(g074, epoch("2019:200:00000")), None);
    assert_eq!(
        metadata.prn_at(g074, epoch("2026:345:00000")),
        Some(prn("G04"))
    );
    assert_eq!(metadata.mass_kg_at(g074, epoch("2018:356:86399")), None);
    assert_eq!(
        metadata
            .mass_kg_at(g074, epoch("2018:357:00000"))
            .map(f64::to_bits),
        Some(2161.0_f64.to_bits())
    );
    assert_eq!(metadata.tx_power_w_at(g074, epoch("2018:356:86399")), None);
    assert_eq!(
        metadata.tx_power_w_at(g074, epoch("2020:001:00000")),
        Some(300)
    );
    let slot = metadata
        .orbital_slot_at(g074, epoch("2020:001:00000"))
        .expect("G074 has a slot");
    assert_eq!((slot.plane, slot.slot.as_str()), ('6', "F4"));
    assert_eq!(slot.comment, "[PL01] March 1, 2023");
    assert_eq!(
        metadata.frequency_channel_at(g074, epoch("2020:001:00000")),
        None
    );

    //  G001 1978-020A  10684 GPS-I           Launched 1978-02-22; NAVSTAR 1
    //  G001 1978:053:00000 1985:199:00000 G04
    //  G001 1978:053:00000 0000:000:00000   455.000 GPS-I; [MA01]
    //  G001 1978:053:00000 0000:000:00000   50  GPS-I; same as GPS-II/IIA; [TP04]
    let g001 = svn("G001");
    let identity = metadata
        .identity_at(g001, epoch("1980:001:00000"))
        .expect("G001 is in the file");
    assert_eq!(identity.svn, g001);
    assert_eq!(identity.prn, Some(prn("G04")));
    assert_eq!(identity.cospar_id.as_deref(), Some("1978-020A"));
    assert_eq!(identity.norad_id, Some(10684));
    assert_eq!(identity.block.as_deref(), Some("GPS-I"));
    assert_eq!(identity.launch_date, Some(epoch("1978:053:00000")));
    assert_eq!(identity.decommission_epoch, Some(epoch("1985:199:00000")));
    assert_eq!(
        identity.mass_kg.map(f64::to_bits),
        Some(455.0_f64.to_bits())
    );
    assert_eq!(identity.tx_power_w, Some(50));
    assert_eq!(identity.frequency_channel, None);
    assert_eq!(
        metadata.identity_for_prn_at(prn("G04"), epoch("1980:001:00000")),
        Some(identity)
    );
    // After its last assignment the satellite keeps its identifiers and has
    // no PRN.
    let later = metadata
        .identity_at(g001, epoch("1990:001:00000"))
        .expect("G001 is in the file");
    assert_eq!(later.prn, None);
    assert_eq!(later.norad_id, Some(10684));

    //  G034 1993:299:00000 2015:314:00000 G04
    //  G034 2016:344:00000 2017:004:00000 G04
    //  G034 2018:066:79200 2020:070:00000 G18
    let g034 = svn("G034");
    assert_eq!(
        metadata.decommission_epoch(g034),
        Some(epoch("2020:070:00000"))
    );
    assert_eq!(metadata.prn_at(g034, epoch("2016:001:00000")), None);
    assert_eq!(
        metadata.prn_at(g034, epoch("2016:350:00000")),
        Some(prn("G04"))
    );
    assert_eq!(
        metadata.prn_at(g034, epoch("2019:001:00000")),
        Some(prn("G18"))
    );

    // A satellite the file does not name.
    assert_eq!(
        metadata.identity_at(svn("G999"), epoch("2020:001:00000")),
        None
    );
    assert_eq!(metadata.svn_for_norad_id(1), None);
    assert_eq!(metadata.svn_at(prn("G40"), epoch("2020:001:00000")), None);
}

#[test]
fn validity_is_half_open() {
    let metadata = public_file();
    let g04 = prn("G04");

    //  G074 2019:009:00000 2019:194:00000 G04
    //  G036 2019:194:00000 2019:282:00000 G04
    //  G074 2019:294:00000 0000:000:00000 G04
    let at = |text: &str| metadata.svn_at(g04, epoch(text));
    assert_eq!(at("2019:193:86399"), Some(svn("G074")));
    assert_eq!(at("2019:194:00000"), Some(svn("G036")));
    assert_eq!(at("2019:281:86399"), Some(svn("G036")));
    assert_eq!(at("2019:282:00000"), None);
    assert_eq!(at("2019:293:86399"), None);
    assert_eq!(at("2019:294:00000"), Some(svn("G074")));

    //  G043 1997:204:00000 2026:114:79200 G13 NANU 2026039
    //  G083 2026:115:00000 0000:000:00000 G13 based on NANU 2026038
    let g13 = prn("G13");
    assert_eq!(
        metadata.svn_at(g13, epoch("2026:114:79199")),
        Some(svn("G043"))
    );
    assert_eq!(metadata.svn_at(g13, epoch("2026:114:79200")), None);
    assert_eq!(
        metadata.svn_at(g13, epoch("2026:115:00000")),
        Some(svn("G083"))
    );
    // A fraction of a second does not move an instant across a bound.
    let last = UtcInstant::from_utc(2026, 4, 24, 21, 59, 59, 999_999).expect("instant");
    assert_eq!(
        metadata.svn_at(g13, MetadataEpoch::from_utc_instant(last).expect("epoch")),
        Some(svn("G043"))
    );
}

#[test]
fn rows_the_format_description_prints_as_examples() {
    let metadata = public_file();

    // Section 2.4:
    //  R802 2014:334:00000 2016:027:00000 R27
    //  R802 2016:027:00000 2016:046:48600 R17
    //  R802 2016:046:52200 0000:000:00000 R09
    let r802 = svn("R802");
    let at = |text: &str| metadata.prn_at(r802, epoch(text));
    assert_eq!(at("2014:333:86399"), None);
    assert_eq!(at("2015:001:00000"), Some(prn("R27")));
    assert_eq!(at("2016:027:00000"), Some(prn("R17")));
    assert_eq!(at("2016:046:48599"), Some(prn("R17")));
    assert_eq!(at("2016:046:48600"), None);
    assert_eq!(at("2016:046:52199"), None);
    assert_eq!(at("2016:046:52200"), Some(prn("R09")));
    //  C101 2015:089:00000 2018:114:36000 C31
    //  C101 2018:114:36060 2018:191:28800 C16
    let c101 = svn("C101");
    assert_eq!(
        metadata.prn_at(c101, epoch("2018:114:35999")),
        Some(prn("C31"))
    );
    assert_eq!(metadata.prn_at(c101, epoch("2018:114:36059")), None);
    assert_eq!(
        metadata.prn_at(c101, epoch("2018:114:36060")),
        Some(prn("C16"))
    );

    // Section 2.5:
    //  R717 2007:011:00000 2007:016:86399   0 [Const_070111.glo]
    //  R717 2007:017:00000 2009:069:86399   4 [Const_070117.glo]
    // The interval is half-open, so the last second of day 16 has no channel.
    let r717 = svn("R717");
    let channel = |text: &str| metadata.frequency_channel_at(r717, epoch(text));
    assert_eq!(channel("2007:011:00000"), Some(0));
    assert_eq!(channel("2007:016:86398"), Some(0));
    assert_eq!(channel("2007:016:86399"), None);
    assert_eq!(channel("2007:017:00000"), Some(4));
    assert_eq!(channel("2010:001:00000"), Some(-7));

    // Section 2.6:
    //  E102 2011:294:00000 2016:288:00000   695.328 [MA08], Issue Date: 2011-10-21
    //  E102 2016:288:00000 0000:000:00000   695.318 [MA08], Issue Date: 2016-10-14
    let e102 = svn("E102");
    let mass = |text: &str| metadata.mass_kg_at(e102, epoch(text)).map(f64::to_bits);
    assert_eq!(mass("2011:293:86399"), None);
    assert_eq!(mass("2016:287:86399"), Some(695.328_f64.to_bits()));
    assert_eq!(mass("2016:288:00000"), Some(695.318_f64.to_bits()));

    // Section 2.9:
    //  E101 2011:294:00000 2014:148:00000  150 [TP01]; nominal power
    //  E101 2014:148:00000 2015:138:00000   95 [TP01,TP02]; temporary back off
    //  E101 2015:138:00000 0000:000:00000  135 [TP01]; reduced power
    let e101 = svn("E101");
    let power = |text: &str| metadata.tx_power_w_at(e101, epoch(text));
    assert_eq!(power("2014:147:86399"), Some(150));
    assert_eq!(power("2014:148:00000"), Some(95));
    assert_eq!(power("2015:138:00000"), Some(135));

    // Section 2.8:
    //  J001 QZSS                 P    0.0011   -0.0016    1.8184 [EG06]
    //  J001 LRA_QZS_1            L    1.1500    0.5500    4.5053 qzs1; [M,p,EL11]
    let j001: Vec<_> = metadata.eccentricities_of(svn("J001")).collect();
    assert_eq!(j001.len(), 2);
    assert_eq!(j001[0].equipment, "QZSS");
    assert_eq!(j001[0].technique, Technique::Gnss);
    assert_eq!(
        j001[0].position_m.map(f64::to_bits),
        [0.0011_f64, -0.0016, 1.8184].map(f64::to_bits)
    );
    assert_eq!(j001[1].equipment, "LRA_QZS_1");
    assert_eq!(j001[1].technique, Technique::Slr);
    assert_eq!(
        j001[1].position_m.map(f64::to_bits),
        [1.15_f64, 0.55, 4.5053].map(f64::to_bits)
    );

    // The file's own row for a centre of mass and for an irregular plane:
    //  E101 2011:294:00000 0000:000:00000   -1.2058   -0.6290    0.5534 GAL-1; [CM12]
    //  E201 2014:234:00000 0000:000:00000 X Ext01  [PL03]
    assert_eq!(
        metadata
            .center_of_mass_at(e101, epoch("2020:001:00000"))
            .map(|position| position.map(f64::to_bits)),
        Some([-1.2058_f64, -0.6290, 0.5534].map(f64::to_bits))
    );
    let slot = metadata
        .orbital_slot_at(svn("E201"), epoch("2020:001:00000"))
        .expect("E201 has a slot");
    assert_eq!((slot.plane, slot.slot.as_str()), ('X', "Ext01"));
}

#[test]
fn prn_reassignments_in_a_time_range() {
    let metadata = public_file();
    let gps = |start: &str, end: &str| -> Vec<PrnReassignment> {
        metadata
            .prn_reassignments(epoch(start), epoch(end))
            .into_iter()
            .filter(|change| change.prn.system == GnssSystem::Gps)
            .collect()
    };
    let summary = |changes: &[PrnReassignment]| -> Vec<(String, String, String, String, String)> {
        changes
            .iter()
            .map(|change| {
                (
                    change.prn.to_string(),
                    change.epoch.to_string(),
                    change.from_svn.to_string(),
                    change.from_end.to_string(),
                    change.to_svn.to_string(),
                )
            })
            .collect()
    };
    let row = |prn: &str, epoch: &str, from: &str, from_end: &str, to: &str| {
        (
            prn.to_string(),
            epoch.to_string(),
            from.to_string(),
            from_end.to_string(),
            to.to_string(),
        )
    };

    // G04 in 2019:
    //  G036 2018:283:00000 2019:005:00000 G04
    //  G074 2019:009:00000 2019:194:00000 G04
    //  G036 2019:194:00000 2019:282:00000 G04
    //  G074 2019:294:00000 0000:000:00000 G04
    // No other GPS PRN changes hands that year.
    assert_eq!(
        summary(&gps("2019:001:00000", "2020:001:00000")),
        vec![
            row("G04", "2019:009:00000", "G036", "2019:005:00000", "G074"),
            row("G04", "2019:194:00000", "G074", "2019:194:00000", "G036"),
            row("G04", "2019:294:00000", "G036", "2019:282:00000", "G074"),
        ]
    );
    // The range is half-open.
    assert_eq!(
        summary(&gps("2019:009:00000", "2019:194:00000")),
        vec![row(
            "G04",
            "2019:009:00000",
            "G036",
            "2019:005:00000",
            "G074"
        )]
    );
    assert!(gps("2019:009:00001", "2019:194:00000").is_empty());

    // 2026:
    //  G051 2000:132:00000 2026:008:79200 G20 NANU 2026006
    //  G082 2026:028:00000 0000:000:00000 G20
    //  G043 1997:204:00000 2026:114:79200 G13 NANU 2026039
    //  G083 2026:115:00000 0000:000:00000 G13 based on NANU 2026038
    assert_eq!(
        summary(&gps("2026:001:00000", "2027:001:00000")),
        vec![
            row("G20", "2026:028:00000", "G051", "2026:008:79200", "G082"),
            row("G13", "2026:115:00000", "G043", "2026:114:79200", "G083"),
        ]
    );

    // The first assignment a PRN has is not a change:
    //  G001 1978:053:00000 1985:199:00000 G04
    assert!(gps("1978:001:00000", "1979:001:00000").is_empty());

    // Every constellation is reported, ordered by epoch. The count for each,
    // over the whole file, is from
    // `fixtures-generators/sat_metadata_expected.py`.
    let all = metadata.prn_reassignments(epoch("1978:001:00000"), epoch("2027:001:00000"));
    assert!(all.windows(2).all(|pair| pair[0].epoch <= pair[1].epoch));
    assert!(all
        .iter()
        .all(|change| change.from_svn != change.to_svn && change.from_end <= change.epoch));
    let count = |system: GnssSystem| {
        all.iter()
            .filter(|change| change.prn.system == system)
            .count()
    };
    assert_eq!(count(GnssSystem::Gps), 84);
    assert_eq!(count(GnssSystem::Glonass), 114);
    assert_eq!(count(GnssSystem::BeiDou), 35);
    assert_eq!(all.len(), 233);

    // R802 took two slots from other satellites. R27 had no satellite before
    // it, so that assignment is not a change:
    //  R802 2014:334:00000 2016:027:00000 R27
    //  R714 2015:103:00000 2016:027:00000 R17
    //  R802 2016:027:00000 2016:046:48600 R17
    //  R736 2010:274:00000 2016:046:51300 R09
    //  R802 2016:046:52200 0000:000:00000 R09
    let r802: Vec<PrnReassignment> = all
        .iter()
        .filter(|change| change.to_svn == svn("R802"))
        .cloned()
        .collect();
    assert_eq!(
        summary(&r802),
        vec![
            row("R17", "2016:027:00000", "R714", "2016:027:00000", "R802"),
            row("R09", "2016:046:52200", "R736", "2016:046:51300", "R802"),
        ]
    );

    // The history of one PRN is in time order whatever the file order.
    let history: Vec<String> = metadata
        .prn_history(prn("G04"))
        .iter()
        .map(|row| row.svn.to_string())
        .collect();
    assert_eq!(history.first().map(String::as_str), Some("G001"));
    assert_eq!(
        history[history.len() - 4..],
        ["G036", "G074", "G036", "G074"]
    );
}

// ── Other public sources ─────────────────────────────────────────────────────

/// One satellite antenna of an ANTEX file: the fields of its
/// `TYPE / SERIAL NO` record and its validity dates.
struct AntexSatellite {
    antenna_type: String,
    prn: String,
    svn: String,
    cospar_id: String,
    valid_from: Option<MetadataEpoch>,
    valid_until: Option<MetadataEpoch>,
}

fn antex_date(line: &str) -> MetadataEpoch {
    let fields: Vec<u32> = line[..30]
        .split_whitespace()
        .map(|field| field.parse().expect("ANTEX date field"))
        .collect();
    MetadataEpoch::from_calendar(fields[0] as u16, fields[1] as u8, fields[2] as u8, 0)
        .expect("ANTEX date")
}

fn antex_satellites(text: &str) -> Vec<AntexSatellite> {
    let mut satellites: Vec<AntexSatellite> = Vec::new();
    let mut in_satellite = false;
    for line in text.lines() {
        let label = line.get(60..).unwrap_or("").trim();
        match label {
            "TYPE / SERIAL NO" => {
                let svn = line[40..50].trim();
                in_satellite = !svn.is_empty();
                if in_satellite {
                    satellites.push(AntexSatellite {
                        antenna_type: line[..20].trim().to_string(),
                        prn: line[20..40].trim().to_string(),
                        svn: svn.to_string(),
                        cospar_id: line[50..60].trim().to_string(),
                        valid_from: None,
                        valid_until: None,
                    });
                }
            }
            "VALID FROM" if in_satellite => {
                satellites.last_mut().expect("satellite").valid_from = Some(antex_date(line));
            }
            "VALID UNTIL" if in_satellite => {
                satellites.last_mut().expect("satellite").valid_until = Some(antex_date(line));
            }
            _ => {}
        }
    }
    satellites
}

#[test]
fn gps_history_agrees_with_the_igs_antex_file() {
    let metadata = public_file();
    let satellites = antex_satellites(ANTEX_GPS);
    // The excerpt holds every GPS satellite antenna of igs20.atx.
    assert_eq!(satellites.len(), 116);

    for satellite in &satellites {
        let svn = svn(&satellite.svn);
        let prn = prn(&satellite.prn);
        assert_eq!(
            metadata.cospar_id(svn),
            Some(satellite.cospar_id.as_str()),
            "{svn}"
        );
        let antennas: Vec<&str> = metadata
            .eccentricities_of(svn)
            .filter(|row| row.technique == Technique::Gnss)
            .map(|row| row.equipment.as_str())
            .collect();
        assert_eq!(antennas, [satellite.antenna_type.as_str()], "{svn}");

        // The two files date some changes days or weeks apart, so the PRN is
        // compared in the middle of the ANTEX interval, and a day into an
        // interval that is still open.
        let from = satellite
            .valid_from
            .expect("VALID FROM")
            .to_utc_instant()
            .unix_microseconds();
        let middle = match satellite.valid_until {
            Some(until) => from + (until.to_utc_instant().unix_microseconds() - from) / 2,
            None => from + 86_400_000_000,
        };
        let middle = MetadataEpoch::from_utc_instant(UtcInstant::from_unix_microseconds(middle))
            .expect("epoch");
        assert_eq!(metadata.prn_at(svn, middle), Some(prn), "{svn} at {middle}");
        assert_eq!(metadata.svn_at(prn, middle), Some(svn), "{prn} at {middle}");
    }
}

fn celestrak_gps_records() -> Vec<constellation::Record> {
    let parsed = omm::parse_json_array(GPS_OPS_JSON).expect("gps-ops OMM array");
    assert!(parsed.skipped.is_empty());
    constellation::from_celestrak_omm(GnssSystem::Gps, &parsed.omms).expect("records")
}

#[test]
fn celestrak_and_navcen_samples_agree_with_the_file() {
    let metadata = public_file();

    // The CelesTrak sample names PRN 3, 5, 13 and 19 with element epochs of
    // 2026-06-01 to 2026-06-03. Its NORAD numbers and international
    // designators are the file's for the satellites on those PRNs that day.
    let june = epoch("2026:154:00000");
    let records = celestrak_gps_records();
    assert_eq!(records.len(), 4);
    for record in &records {
        let prn = GnssSatelliteId::new(GnssSystem::Gps, record.prn as u8).expect("PRN");
        let identity = metadata
            .identity_for_prn_at(prn, june)
            .expect("the PRN is assigned");
        assert_eq!(identity.norad_id, Some(record.norad_id), "{prn}");
        let celestrak = record.source.celestrak.as_ref().expect("provenance");
        assert_eq!(identity.cospar_id, celestrak.object_id, "{prn}");
    }

    // The NAVCEN sample lists SVN 69, 50, 43 and 59 on those PRNs, with SVN 43
    // being decommissioned on 24 APR 2026. The file has the same four
    // satellites on them at noon that day, and ends SVN 43's assignment that
    // evening.
    let statuses = constellation::parse_navcen(NAVCEN_HTML).expect("NAVCEN statuses");
    assert_eq!(statuses.len(), 4);
    let april = MetadataEpoch::from_calendar(2026, 4, 24, 43_200).expect("epoch");
    for status in &statuses {
        let prn = GnssSatelliteId::new(GnssSystem::Gps, status.prn as u8).expect("PRN");
        assert_eq!(
            metadata.svn_at(prn, april).map(Svn::number),
            status.svn,
            "{prn}"
        );
    }
    assert_eq!(
        metadata
            .decommission_epoch(svn("G043"))
            .map(MetadataEpoch::calendar_date),
        Some((2026, 4, 24))
    );
}

#[test]
fn glonass_channels_agree_with_the_slot_table() {
    let metadata = public_file();
    let june = epoch("2026:154:00000");
    for slot in 1..=24_u8 {
        let prn = GnssSatelliteId::new(GnssSystem::Glonass, slot).expect("slot");
        let identity = metadata
            .identity_for_prn_at(prn, june)
            .expect("the slot is occupied");
        assert_eq!(
            identity.frequency_channel,
            glonass_fdma_channel(u16::from(slot)),
            "{prn} {}",
            identity.svn
        );
    }
}

// ── Constellation snapshots ──────────────────────────────────────────────────

#[test]
fn constellation_at_an_epoch_carries_svn_block_and_norad_id() {
    let metadata = public_file();

    // The SVN on each of PRN 1 to 32 at two epochs, from
    // `fixtures-generators/sat_metadata_expected.py`.
    let svns_2019 = [
        63, 61, 69, 74, 50, 67, 48, 72, 68, 73, 46, 58, 43, 41, 55, 56, 53, 34, 59, 51, 45, 47, 60,
        65, 62, 71, 66, 44, 57, 64, 52, 70,
    ];
    let svns_2026 = [
        80, 61, 69, 74, 50, 67, 48, 72, 68, 73, 78, 58, 83, 77, 55, 56, 53, 75, 59, 82, 81, 44, 76,
        65, 62, 71, 66, 79, 57, 64, 52, 70,
    ];
    for (text, svns) in [("2019:100:00000", svns_2019), ("2026:154:00000", svns_2026)] {
        let catalog = from_sat_metadata_at(GnssSystem::Gps, &metadata, epoch(text));
        assert_eq!(catalog.epoch, epoch(text));
        assert!(catalog.without_norad_id.is_empty());
        assert_eq!(catalog.records.len(), 32);
        for (index, dated) in catalog.records.iter().enumerate() {
            let record = &dated.record;
            assert_eq!(record.system, GnssSystem::Gps);
            assert_eq!(usize::from(record.prn), index + 1);
            assert_eq!(record.svn, Some(svns[index]));
            assert_eq!(record.sp3_id, format!("G{:02}", index + 1));
            assert_eq!(record.fdma_channel, None);
            assert!(record.active && record.usable);
            assert_eq!(record.source, constellation::RecordSource::default());

            let source = dated.metadata.as_ref().expect("metadata");
            assert_eq!(dated.metadata_conflict, None);
            assert_eq!(
                source.svn,
                Svn::new(GnssSystem::Gps, svns[index]).expect("SVN")
            );
            assert_eq!(source.norad_id, Some(record.norad_id));
            assert_eq!(source.norad_id, metadata.norad_id(source.svn));
            assert_eq!(source.block.as_deref(), metadata.block(source.svn));
            assert_eq!(source.cospar_id.as_deref(), metadata.cospar_id(source.svn));
        }
        let records = dated_records(&catalog.records);
        assert!(constellation::is_valid(&constellation::validate(&records)));
    }

    //  G083 2026-087A  68791 GPS-IIIA        Launched 2026-04-21; NAVSTAR 86
    let catalog = from_sat_metadata_at(GnssSystem::Gps, &metadata, epoch("2026:154:00000"));
    let g13 = &catalog.records[12];
    assert_eq!(g13.record.norad_id, 68791);
    let source = g13.metadata.as_ref().expect("metadata");
    assert_eq!(source.block.as_deref(), Some("GPS-IIIA"));
    assert_eq!(source.cospar_id.as_deref(), Some("2026-087A"));

    // Two dated snapshots show the year's two changes of satellite:
    //  G043 1997-035A  24876 ...  G083 2026-087A  68791 ...
    //  G051 2000-025A  26360 ...  G082 2026-017A  67588 ...
    let january = from_sat_metadata_at(GnssSystem::Gps, &metadata, epoch("2026:001:00000"));
    let diff = constellation::diff(
        &dated_records(&january.records),
        &dated_records(&catalog.records),
    );
    assert!(diff.added.is_empty() && diff.removed.is_empty());
    let svn_changes: Vec<_> = diff
        .svn_changed
        .iter()
        .map(|change| (change.prn, change.from, change.to))
        .collect();
    assert_eq!(
        svn_changes,
        vec![(13, Some(43), Some(83)), (20, Some(51), Some(82))]
    );
    let norad_changes: Vec<_> = diff
        .norad_reassigned
        .iter()
        .map(|change| (change.prn, change.from, change.to))
        .collect();
    assert_eq!(norad_changes, vec![(13, 24876, 68791), (20, 26360, 67588)]);

    // GLONASS records carry the channel the file gives at the epoch where it
    // lies in the `-7..=6` allocation; the channel of each of the 28 slots is
    // from `fixtures-generators/sat_metadata_expected.py`, which gives `R25`
    // none and `R28` channel 7.
    //  R802 2016:328:00000 0000:000:00000  -2 [Const_161123.glo]
    let glonass = from_sat_metadata_at(GnssSystem::Glonass, &metadata, epoch("2026:154:00000"));
    assert_eq!(glonass.records.len(), 28);
    let channels: Vec<Option<i8>> = glonass
        .records
        .iter()
        .map(|dated| dated.record.fdma_channel)
        .collect();
    let mut expected: Vec<Option<i8>> = [
        1, -4, 5, 6, 1, -4, 5, 6, -2, -7, 0, -1, -2, -7, 0, -1, 4, -3, 3, 2, 4, -3, 3, 2,
    ]
    .map(Some)
    .to_vec();
    expected.extend([None, Some(-6), Some(-5), None]);
    assert_eq!(channels, expected);
    let r09 = &glonass.records[8];
    assert_eq!(r09.record.sp3_id, "R09");
    assert_eq!(r09.record.svn, Some(802));
    assert_eq!(r09.record.norad_id, 40315);
    assert_eq!(r09.record.fdma_channel, Some(-2));
    assert_eq!(
        r09.metadata
            .as_ref()
            .and_then(|source| source.block.as_deref()),
        Some("GLO-K1B")
    );

    // A constellation with no satellite in the file has no records.
    let sbas = from_sat_metadata_at(GnssSystem::Sbas, &metadata, epoch("2026:154:00000"));
    assert!(sbas.records.is_empty() && sbas.without_norad_id.is_empty());
}

/// `Record::fdma_channel` is documented as a channel in `-7..=6`. The file
/// states channels above that range, and a record built from it keeps such a
/// channel in `SatMetadataSource::frequency_channel` alone.
#[test]
fn glonass_record_channel_stays_in_the_fdma_allocation() {
    let metadata = public_file();
    let at = |text: &str| from_sat_metadata_at(GnssSystem::Glonass, &metadata, epoch(text));
    let channels = |catalog: &constellation::DatedCatalog, sp3_id: &str| {
        let dated = catalog
            .records
            .iter()
            .find(|dated| dated.record.sp3_id == sp3_id)
            .expect("the slot is occupied");
        let source = dated.metadata.as_ref().expect("metadata");
        (dated.record.fdma_channel, source.frequency_channel)
    };

    // A satellite of the 2026 constellation on channel 7:
    //  R719 2025:289:07200 2026:244:00000 R28 start time from tracking data
    //  R719 2025:289:00000 2026:244:00000   7 [FC11,FC12]
    let june = at("2026:154:00000");
    assert_eq!(channels(&june, "R28"), (None, Some(7)));
    // A channel in the allocation is in both places, and a satellite the file
    // gives no channel has none in either:
    //  R733 2025:358:20490 0000:000:00000 R27 start time from tracking data
    //  R720 2025:136:78300 0000:000:00000 R25
    assert_eq!(channels(&june, "R27"), (Some(-5), Some(-5)));
    assert_eq!(channels(&june, "R25"), (None, None));

    // The slots and the channel the file states for each, at the file's
    // creation epoch and in 1998, from
    // `fixtures-generators/sat_metadata_expected.py`. The open-ended rows give
    // two satellites channel 7 at the creation epoch:
    //  R723 2026:293:19860 0000:000:00000   7 NAGU 052-261020
    //  R721 2026:344:04500 0000:000:00000   7 NAGU 072-261210
    // and the 1998 constellation used channels up to 24:
    //  R760 1994:101:00000 1999:252:00000  24 [FC01] end date [FC02]
    let created: [(u16, Option<i8>); 30] = [
        (1, Some(1)),
        (2, Some(-4)),
        (3, Some(5)),
        (4, Some(6)),
        (5, Some(1)),
        (6, Some(-4)),
        (7, Some(5)),
        (8, Some(6)),
        (9, Some(-2)),
        (10, Some(-7)),
        (11, Some(0)),
        (12, Some(-1)),
        (13, Some(-2)),
        (14, Some(-7)),
        (15, Some(0)),
        (16, Some(-1)),
        (17, Some(4)),
        (18, Some(-3)),
        (19, Some(3)),
        (20, Some(2)),
        (21, Some(4)),
        (22, Some(-3)),
        (23, Some(3)),
        (24, Some(2)),
        (25, None),
        (26, Some(-6)),
        (27, Some(-5)),
        (28, Some(7)),
        (29, Some(-5)),
        (30, Some(7)),
    ];
    let in_1998: [(u16, Option<i8>); 17] = [
        (3, Some(21)),
        (4, Some(12)),
        (6, Some(13)),
        (9, Some(6)),
        (10, Some(9)),
        (11, Some(4)),
        (12, Some(22)),
        (13, Some(6)),
        (14, Some(9)),
        (15, Some(4)),
        (16, Some(22)),
        (17, Some(24)),
        (18, Some(10)),
        (19, None),
        (20, Some(1)),
        (22, Some(10)),
        (23, None),
    ];
    for (text, stated) in [
        ("2026:345:52596", created.as_slice()),
        ("1998:001:00000", in_1998.as_slice()),
    ] {
        let catalog = at(text);
        assert!(catalog.without_norad_id.is_empty(), "{text}");
        let found: Vec<(u16, Option<i8>, Option<i8>)> = catalog
            .records
            .iter()
            .map(|dated| {
                let source = dated.metadata.as_ref().expect("metadata");
                (
                    dated.record.prn,
                    source.frequency_channel,
                    dated.record.fdma_channel,
                )
            })
            .collect();
        let expected: Vec<(u16, Option<i8>, Option<i8>)> = stated
            .iter()
            .map(|&(slot, channel)| {
                (
                    slot,
                    channel,
                    channel.filter(|channel| (-7..=6).contains(channel)),
                )
            })
            .collect();
        assert_eq!(found, expected, "{text}");
    }

    let created = at("2026:345:52596");
    assert_eq!(channels(&created, "R28"), (None, Some(7)));
    assert_eq!(channels(&created, "R30"), (None, Some(7)));
    let in_1998 = at("1998:001:00000");
    assert_eq!(channels(&in_1998, "R17"), (None, Some(24)));
    assert_eq!(channels(&in_1998, "R09"), (Some(6), Some(6)));
}

#[test]
fn overlay_fills_svn_where_the_catalog_numbers_agree() {
    let metadata = public_file();
    let records = celestrak_gps_records();
    assert!(records.iter().all(|record| record.svn.is_none()));

    // On 2026-06-03 the file has the sample's four satellites on its PRNs.
    let dated = merge_sat_metadata_at(&records, &metadata, epoch("2026:154:00000"));
    let overlay: Vec<_> = dated
        .iter()
        .map(|dated| {
            let source = dated.metadata.as_ref().expect("metadata");
            assert_eq!(dated.metadata_conflict, None);
            assert_eq!(source.norad_id, Some(dated.record.norad_id));
            (
                dated.record.prn,
                dated.record.svn,
                source.svn.to_string(),
                source.block.clone().expect("block"),
            )
        })
        .collect();
    assert_eq!(
        overlay,
        vec![
            (3, Some(69), "G069".to_string(), "GPS-IIF".to_string()),
            (5, Some(50), "G050".to_string(), "GPS-IIR-M".to_string()),
            (13, Some(83), "G083".to_string(), "GPS-IIIA".to_string()),
            (19, Some(59), "G059".to_string(), "GPS-IIR-B".to_string()),
        ]
    );
    // Nothing but `svn` changes on a record.
    for (dated, record) in dated.iter().zip(&records) {
        let mut expected = record.clone();
        expected.svn = dated.record.svn;
        assert_eq!(dated.record, expected);
    }

    // On 2026-04-01 PRN 13 was still SVN 43, a different satellite from the
    // one the sample names, so that record is left alone and the file's
    // satellite is reported as a conflict.
    let dated = merge_sat_metadata_at(&records, &metadata, epoch("2026:091:00000"));
    let g13 = dated
        .iter()
        .find(|dated| dated.record.prn == 13)
        .expect("PRN 13");
    assert_eq!(g13.record, records[2]);
    assert_eq!(g13.metadata, None);
    let conflict = g13.metadata_conflict.as_ref().expect("conflict");
    assert_eq!(conflict.svn, svn("G043"));
    assert_eq!(conflict.norad_id, Some(24876));
    assert_eq!(conflict.block.as_deref(), Some("GPS-IIR-A"));
    assert_eq!(conflict.cospar_id.as_deref(), Some("1997-035A"));
    assert_eq!(
        dated
            .iter()
            .filter(|dated| dated.metadata.is_some())
            .map(|dated| (dated.record.prn, dated.record.svn))
            .collect::<Vec<_>>(),
        vec![(3, Some(69)), (5, Some(50)), (19, Some(59))]
    );

    // The overlay replaces an SVN an earlier overlay set, and leaves alone a
    // record whose PRN the file assigns to no satellite.
    let mut edited = records.clone();
    edited[0].svn = Some(1);
    edited[1].prn = 40;
    edited[1].sp3_id = "G40".to_string();
    edited[3].system = GnssSystem::Sbas;
    edited[3].prn = 133;
    let dated = merge_sat_metadata_at(&edited, &metadata, epoch("2026:154:00000"));
    assert_eq!(dated[0].record.svn, Some(69));
    let g40 = dated
        .iter()
        .find(|dated| dated.record.prn == 40)
        .expect("PRN 40");
    assert_eq!(g40.record, edited[1]);
    assert_eq!((&g40.metadata, &g40.metadata_conflict), (&None, &None));
    let sbas = dated
        .iter()
        .find(|dated| dated.record.system == GnssSystem::Sbas)
        .expect("SBAS record");
    assert_eq!(sbas.record, edited[3]);
    assert_eq!((&sbas.metadata, &sbas.metadata_conflict), (&None, &None));
    // Records come back sorted by system, then PRN.
    assert!(dated.windows(2).all(|pair| {
        (pair[0].record.system, pair[0].record.prn) <= (pair[1].record.system, pair[1].record.prn)
    }));
}

// ── Epochs and SVNs ──────────────────────────────────────────────────────────

#[test]
fn epochs_convert_and_order() {
    let day = epoch("2019:294:00000");
    assert_eq!(
        (day.year(), day.day_of_year(), day.second_of_day()),
        (2019, 294, 0)
    );
    assert_eq!(day.calendar_date(), (2019, 10, 21));
    assert_eq!(day.to_string(), "2019:294:00000");
    assert_eq!(MetadataEpoch::from_calendar(2019, 10, 21, 0), Ok(day));
    assert_eq!(MetadataEpoch::new(2019, 294, 0), Ok(day));
    assert_eq!(
        Some(day.to_utc_instant()),
        UtcInstant::from_utc(2019, 10, 21, 0, 0, 0, 0)
    );
    assert_eq!(
        MetadataEpoch::from_utc_instant(day.to_utc_instant()),
        Ok(day)
    );

    // Leap day, and the last second of a leap year.
    assert_eq!(epoch("2020:060:00000").calendar_date(), (2020, 2, 29));
    assert_eq!(epoch("2020:366:86399").calendar_date(), (2020, 12, 31));
    assert_eq!(
        Some(epoch("2020:366:86399").to_utc_instant()),
        UtcInstant::from_utc(2020, 12, 31, 23, 59, 59, 0)
    );
    // Second 86400 is the next midnight, across a year too.
    assert_eq!(epoch("2019:194:86400"), epoch("2019:195:00000"));
    assert_eq!(epoch("2019:365:86400"), epoch("2020:001:00000"));
    assert_eq!(epoch("2019:365:86400").to_string(), "2020:001:00000");
    // A fraction of a second is dropped, before 1970 as well.
    let instant = UtcInstant::from_utc(1969, 12, 31, 23, 59, 59, 500_000).expect("instant");
    assert_eq!(
        MetadataEpoch::from_utc_instant(instant),
        Ok(epoch("1969:365:86399"))
    );

    let mut ordered = [
        epoch("2020:001:00000"),
        epoch("2019:365:86399"),
        epoch("2019:365:00000"),
        epoch("1978:053:00000"),
    ];
    ordered.sort();
    let text: Vec<String> = ordered.iter().map(ToString::to_string).collect();
    assert_eq!(
        text,
        [
            "1978:053:00000",
            "2019:365:00000",
            "2019:365:86399",
            "2020:001:00000"
        ]
    );

    let invalid = |result: Result<MetadataEpoch, SatMetadataError>| {
        matches!(result, Err(SatMetadataError::InvalidEpoch { .. }))
    };
    assert!(invalid(MetadataEpoch::new(0, 1, 0)));
    assert!(invalid(MetadataEpoch::new(10_000, 1, 0)));
    assert!(invalid(MetadataEpoch::new(2019, 0, 0)));
    assert!(invalid(MetadataEpoch::new(2019, 366, 0)));
    assert!(invalid(MetadataEpoch::new(2019, 1, 86_401)));
    assert!(invalid(MetadataEpoch::new(9999, 365, 86_400)));
    assert!(invalid(MetadataEpoch::from_calendar(2019, 2, 29, 0)));
    assert!(invalid(MetadataEpoch::from_calendar(2019, 13, 1, 0)));
    assert!(invalid(MetadataEpoch::from_calendar(2019, 4, 31, 0)));
    assert!(invalid(MetadataEpoch::from_utc_instant(
        UtcInstant::from_unix_microseconds(i64::MAX)
    )));
    assert!(invalid(MetadataEpoch::from_utc_instant(
        UtcInstant::from_unix_microseconds(i64::MIN)
    )));
    for text in [
        "0000:000:00000",
        "2019:294:0000",
        "2019:294:000000",
        "2019-294-00000",
        " 2019:294:00000",
        "19:294:00000",
        "2019:2x4:00000",
    ] {
        assert!(invalid(text.parse()), "{text:?}");
    }
}

#[test]
fn svns_spell_and_parse() {
    let g074 = svn("G074");
    assert_eq!((g074.system(), g074.number()), (GnssSystem::Gps, 74));
    assert_eq!(g074.to_string(), "G074");
    assert_eq!(Svn::new(GnssSystem::Gps, 74), Ok(g074));
    assert_eq!(svn("I001").system(), GnssSystem::Navic);
    assert_eq!(svn("R802").to_string(), "R802");
    assert!(svn("G074") < svn("G075") && svn("G999") < svn("R001"));

    let invalid = |result: Result<Svn, SatMetadataError>| {
        matches!(result, Err(SatMetadataError::InvalidSvn { .. }))
    };
    assert!(invalid(Svn::new(GnssSystem::Sbas, 1)));
    assert!(invalid(Svn::new(GnssSystem::Gps, 1000)));
    for text in [
        "", "G74", "G0074", "X074", "S120", "g074", "G07A", " G074", "G-74",
    ] {
        assert!(invalid(text.parse()), "{text:?}");
    }
}

// ── Strict reading ───────────────────────────────────────────────────────────

#[test]
fn a_file_with_no_blocks_reads_as_empty() {
    let metadata = SatelliteMetadata::parse(&snx(&[])).expect("header and footer alone read");
    assert!(metadata.identifiers().is_empty() && metadata.prn_assignments().is_empty());
    assert!(metadata.other_blocks().is_empty());
    assert_eq!(metadata.header().created, Some(epoch("2026:345:52596")));
    assert_eq!(metadata.satellites_at(epoch("2020:001:00000")), vec![]);
    assert_eq!(
        metadata.prn_reassignments(epoch("1978:001:00000"), epoch("2030:001:00000")),
        vec![]
    );

    // Comment lines may stand anywhere, blank lines carry nothing, and blank
    // lines may follow the footer.
    let text = format!(
        "{HEADER}\n*comment\n\n   \n+SATELLITE/PRN\n*SVN_ Valid_From____\n\n    \n{PRN_ROW}\n\
         -SATELLITE/PRN\n*comment\n%ENDSNX\n\n  \n"
    );
    let metadata = SatelliteMetadata::parse(&text).expect("comments and blank lines read");
    assert_eq!(metadata.prn_assignments().len(), 1);
    assert_eq!(metadata.prn_assignments()[0].line, 9);
}

#[test]
fn header_and_footer_are_required() {
    assert_eq!(error(""), SatMetadataError::MissingHeader);
    assert_eq!(
        error("+SATELLITE/PRN\n-SATELLITE/PRN\n%ENDSNX\n"),
        SatMetadataError::MissingHeader
    );
    assert_eq!(
        error(&format!("*comment\n{HEADER}\n%ENDSNX\n")),
        SatMetadataError::MissingHeader
    );

    let header_error = |header: String| match error(&format!("{header}\n%ENDSNX\n")) {
        SatMetadataError::InvalidHeader { field, .. } => field,
        other => panic!("expected InvalidHeader for {header:?}, got {other:?}"),
    };
    assert_eq!(
        header_error(HEADER.replace("2.02", "2,02")),
        "Format Version"
    );
    assert_eq!(
        header_error(HEADER.replace("2.02", "2.2 ")),
        "Format Version"
    );
    assert_eq!(header_error("%=SNX 2.02".to_string()), "File Agency Code");
    assert_eq!(header_error("%=SNX 2.02 DLR".to_string()), "Creation Time");
    // 2026 has 365 days.
    assert_eq!(
        header_error(HEADER.replace("26:345", "26:366")),
        "Creation Time"
    );
    assert_eq!(
        header_error(HEADER.replace("78:053:00000", "78:053:0000 ")),
        "Start Time"
    );
    assert_eq!(
        header_error(HEADER.replace(" 00:000:00000", " 00:000:00001")),
        "End Time"
    );
    assert_eq!(
        header_error(HEADER.replace("DLR 26", "DLR26 ")),
        "File Agency Code"
    );
    assert_eq!(
        header_error(HEADER.replace("SNX 2", "SNX_2")),
        "Document Type"
    );
    assert_eq!(
        header_error(HEADER.replace("DLR 78", "DL\u{e9} 78")),
        "line"
    );

    // A two-digit year of 50 or less is in the 2000s, the rest in the 1900s.
    let header = HEADER.replace("26:345:52596", "50:001:00000");
    let text = format!(
        "{}\n%ENDSNX\n",
        header.replace("78:053:00000", "51:001:00000")
    );
    let metadata = SatelliteMetadata::parse(&text).expect("header reads");
    assert_eq!(metadata.header().created, Some(epoch("2050:001:00000")));
    assert_eq!(metadata.header().data_start, Some(epoch("1951:001:00000")));

    assert_eq!(
        error(&format!("{HEADER}\n")),
        SatMetadataError::MissingFooter
    );
    assert_eq!(
        error(&format!("{HEADER}\n+FILE/COMMENT\n-FILE/COMMENT\n")),
        SatMetadataError::MissingFooter
    );
    assert_eq!(
        error(&format!("{}+FILE/COMMENT\n", snx(&[]))),
        SatMetadataError::ContentAfterFooter { line: 3 }
    );
    assert_eq!(
        error(&format!("{}\n%ENDSNX\n", snx(&[]))),
        SatMetadataError::ContentAfterFooter { line: 4 }
    );
    assert_eq!(
        error(&snx(&[HEADER])),
        SatMetadataError::UnexpectedControlLine { line: 2 }
    );
    assert_eq!(
        error(&snx(&["%END"])),
        SatMetadataError::UnexpectedControlLine { line: 2 }
    );
}

#[test]
fn block_structure_is_checked() {
    assert_eq!(
        error(&snx(&["+SATELLITE/PRN"])),
        SatMetadataError::UnterminatedBlock {
            line: 2,
            block: "SATELLITE/PRN".to_string()
        }
    );
    assert_eq!(
        error(&format!("{HEADER}\n*comment\n+FILE/COMMENT\n text\n")),
        SatMetadataError::UnterminatedBlock {
            line: 3,
            block: "FILE/COMMENT".to_string()
        }
    );
    assert_eq!(
        error(&snx(&["+SATELLITE/PRN", "+SATELLITE/MASS"])),
        SatMetadataError::NestedBlock {
            line: 3,
            open: "SATELLITE/PRN".to_string(),
            found: "SATELLITE/MASS".to_string()
        }
    );
    assert_eq!(
        error(&snx(&["-SATELLITE/PRN"])),
        SatMetadataError::UnmatchedBlockEnd {
            line: 2,
            found: "SATELLITE/PRN".to_string(),
            open: None
        }
    );
    assert_eq!(
        error(&snx(&["+SATELLITE/PRN", "-SATELLITE/MASS"])),
        SatMetadataError::UnmatchedBlockEnd {
            line: 3,
            found: "SATELLITE/MASS".to_string(),
            open: Some("SATELLITE/PRN".to_string())
        }
    );
    assert_eq!(
        error(&snx(&["+FILE/COMMENT", "-FILE/REFERENCE"])),
        SatMetadataError::UnmatchedBlockEnd {
            line: 3,
            found: "FILE/REFERENCE".to_string(),
            open: Some("FILE/COMMENT".to_string())
        }
    );
    for title in ["+", "+   ", "-"] {
        assert_eq!(
            error(&snx(&[title])),
            SatMetadataError::MissingBlockName { line: 2 },
            "{title:?}"
        );
    }
    assert_eq!(
        error(&snx(&[PRN_ROW])),
        SatMetadataError::DataOutsideBlock { line: 2 }
    );
    // A row that begins in column 1, and a line that begins with a tab or
    // any other character, are not SINEX lines.
    for line in [PRN_ROW.trim_start(), "\tG074", "#comment", "\u{e9}"] {
        assert_eq!(
            error(&snx(&["+SATELLITE/PRN", line, "-SATELLITE/PRN"])),
            SatMetadataError::InvalidLineStart { line: 3 },
            "{line:?}"
        );
    }
    assert_eq!(
        error(&snx(&[
            "+SATELLITE/PRN",
            "-SATELLITE/PRN",
            "+SATELLITE/MASS",
            "-SATELLITE/MASS",
            "+SATELLITE/PRN",
            "-SATELLITE/PRN",
        ])),
        SatMetadataError::DuplicateBlock {
            line: 6,
            block: "SATELLITE/PRN"
        }
    );
}

#[test]
fn unknown_blocks_are_kept_as_written() {
    let text = snx(&[
        "+SATELLITE/CLOCK",
        "*SVN_ Valid_From____ Valid_To______ Clock",
        " G074 2019:294:00000 0000:000:00000 RB3  not a modelled row \u{e9}",
        "",
        " ",
        "-SATELLITE/CLOCK",
        "+SATELLITE/PRN",
        PRN_ROW,
        "-SATELLITE/PRN",
        "+SOLUTION/MATRIX_ESTIMATE L COVA",
        "     1     1  1.0",
        "-SOLUTION/MATRIX_ESTIMATE L COVA",
        "+SATELLITE/CLOCK",
        "-SATELLITE/CLOCK",
    ]);
    let metadata = SatelliteMetadata::parse(&text).expect("unknown blocks read");
    assert_eq!(metadata.prn_assignments().len(), 1);

    let blocks = metadata.other_blocks();
    assert_eq!(blocks.len(), 3);
    assert_eq!(
        (blocks[0].name.as_str(), blocks[0].line),
        ("SATELLITE/CLOCK", 2)
    );
    assert_eq!(
        blocks[0].lines,
        [
            "*SVN_ Valid_From____ Valid_To______ Clock",
            " G074 2019:294:00000 0000:000:00000 RB3  not a modelled row \u{e9}",
            "",
            " ",
        ]
    );
    assert_eq!(blocks[0].title, "+SATELLITE/CLOCK");
    assert_eq!(
        (blocks[1].name.as_str(), blocks[1].line),
        ("SOLUTION/MATRIX_ESTIMATE", 11)
    );
    // The title line keeps what follows the name.
    assert_eq!(blocks[1].title, "+SOLUTION/MATRIX_ESTIMATE L COVA");
    assert_eq!(blocks[1].lines, ["     1     1  1.0"]);
    assert_eq!(
        (blocks[2].name.as_str(), blocks[2].line),
        ("SATELLITE/CLOCK", 14)
    );
    assert!(blocks[2].lines.is_empty());
}

#[test]
fn identifier_rows_are_read_by_column() {
    let block = "SATELLITE/IDENTIFIER";
    let metadata =
        SatelliteMetadata::parse(&one_block(block, &[IDENTIFIER_ROW])).expect("row reads");
    let row = &metadata.identifiers()[0];
    assert_eq!(row.svn, svn("G074"));
    assert_eq!(row.cospar_id.as_deref(), Some("2018-109A"));
    assert_eq!(row.norad_id, Some(43873));
    assert_eq!(row.block.as_deref(), Some("GPS-IIIA"));
    assert_eq!(row.comment, "Launched 2018-12-23; NAVSTAR 77");
    assert_eq!(row.line, 3);

    // A row may end where its last field ends.
    let short = " G074 2018-109A  43873 GPS-IIIA";
    let metadata = SatelliteMetadata::parse(&one_block(block, &[short])).expect("row reads");
    assert_eq!(metadata.identifiers()[0].block.as_deref(), Some("GPS-IIIA"));
    assert_eq!(metadata.identifiers()[0].comment, "");
    assert_eq!(metadata.launch_date(svn("G074")), None);

    // SINEX writes a character field with no information as dashes and a
    // missing number as zero.
    let unset = format!(
        " G074 {} {:>6} {} not yet catalogued",
        "-".repeat(9),
        0,
        "-".repeat(15)
    );
    let metadata = SatelliteMetadata::parse(&one_block(block, &[&unset])).expect("row reads");
    let row = &metadata.identifiers()[0];
    assert_eq!(
        (&row.cospar_id, row.norad_id, &row.block),
        (&None, None, &None)
    );
    assert_eq!(metadata.svn_for_norad_id(0), None);
    // Two rows with no catalog number and no COSPAR ID do not repeat one.
    let second = unset.replace("G074", "G075");
    SatelliteMetadata::parse(&one_block(block, &[&unset, &second])).expect("rows read");

    let cases = [
        (IDENTIFIER_ROW.replace(" G074", " S074"), "SVN"),
        (IDENTIFIER_ROW.replace(" G074", " g074"), "SVN"),
        (IDENTIFIER_ROW.replace(" G074", " G07A"), "SVN"),
        (IDENTIFIER_ROW.replace(" G074", " G 74"), "SVN"),
        (IDENTIFIER_ROW.replace("G074 2018", "G074X2018"), "SVN"),
        (
            IDENTIFIER_ROW.replace("2018-109A", "2018-109a"),
            "COSPAR ID",
        ),
        (
            IDENTIFIER_ROW.replace("2018-109A", "2018_109A"),
            "COSPAR ID",
        ),
        (
            IDENTIFIER_ROW.replace("2018-109A", "18-109A  "),
            "COSPAR ID",
        ),
        (
            IDENTIFIER_ROW.replace("2018-109A", "         "),
            "COSPAR ID",
        ),
        (
            IDENTIFIER_ROW.replace("2018-109A ", "2018-109AB"),
            "COSPAR ID",
        ),
        (IDENTIFIER_ROW.replace(" 43873", " 4387X"), "SatCat"),
        (IDENTIFIER_ROW.replace(" 43873", "-43873"), "SatCat"),
        (IDENTIFIER_ROW.replace(" 43873", "4 3873"), "SatCat"),
        (IDENTIFIER_ROW.replace(" 43873", "      "), "SatCat"),
        (IDENTIFIER_ROW.replace(" 43873 ", " 438730"), "SatCat"),
        (IDENTIFIER_ROW.replace("GPS-IIIA", "        "), "Block"),
        (
            IDENTIFIER_ROW.replace("GPS-IIIA        L", "GPS-IIIA-BLOCK-XL"),
            "Block",
        ),
        (IDENTIFIER_ROW.replace("NAVSTAR", "NAVST\u{c4}R"), "line"),
    ];
    for (row, field) in cases {
        assert_eq!(field_error(block, &row), (3, block, field), "{row:?}");
    }

    let duplicate = |second: String| match error(&one_block(block, &[IDENTIFIER_ROW, &second])) {
        SatMetadataError::DuplicateIdentifier {
            line: 4,
            other_line: 3,
            field,
        } => field,
        other => panic!("expected DuplicateIdentifier for {second:?}, got {other:?}"),
    };
    assert_eq!(duplicate(IDENTIFIER_ROW.to_string()), "SVN");
    assert_eq!(
        duplicate(
            IDENTIFIER_ROW
                .replace("G074", "G075")
                .replace("43873", "43874")
        ),
        "COSPAR ID"
    );
    assert_eq!(
        duplicate(
            IDENTIFIER_ROW
                .replace("G074", "G075")
                .replace("109A", "109B")
        ),
        "SatCat"
    );
}

#[test]
fn launch_date_is_read_from_the_comment() {
    let block = "SATELLITE/IDENTIFIER";
    let launch = |comment: &str| {
        let row = IDENTIFIER_ROW.replace("Launched 2018-12-23; NAVSTAR 77", comment);
        SatelliteMetadata::parse(&one_block(block, &[&row]))
            .expect("row reads")
            .launch_date(svn("G074"))
    };
    assert_eq!(
        launch("Launched 2018-12-23; NAVSTAR 77"),
        Some(epoch("2018:357:00000"))
    );
    assert_eq!(launch("Launched 2018-12-23"), Some(epoch("2018:357:00000")));
    assert_eq!(
        launch("Launched 2020-02-29, leap day"),
        Some(epoch("2020:060:00000"))
    );
    for comment in [
        "",
        "NAVSTAR 77",
        "launched 2018-12-23",
        "Launched 2018-12-2",
        "Launched 2018-12-231",
        "Launched 2018/12/23",
        "Launched 2019-02-29",
        "Launched 2018-13-01",
        "Launched 0000-01-01",
        "To be launched 2018-12-23",
    ] {
        assert_eq!(launch(comment), None, "{comment:?}");
    }
}

#[test]
fn validity_fields_are_read_by_column() {
    let block = "SATELLITE/PRN";
    let read = |row: &str| SatelliteMetadata::parse(&one_block(block, &[row])).expect("row reads");
    let metadata = read(PRN_ROW);
    let row = &metadata.prn_assignments()[0];
    assert_eq!((row.svn, row.prn), (svn("G074"), prn("G04")));
    assert_eq!(row.validity.start(), Some(epoch("2019:294:00000")));
    assert_eq!(row.validity.end(), None);
    assert!(!row.validity.contains(epoch("2019:293:86399")));
    assert!(row.validity.contains(epoch("2019:294:00000")));
    assert!(row.validity.contains(epoch("9999:365:86399")));
    assert_eq!(row.comment, "");

    // An all-zero start leaves the beginning open.
    let metadata = read(" G036 0000:000:00000 2019:282:00000 G04 since before the file");
    let row = &metadata.prn_assignments()[0];
    assert_eq!(row.validity.start(), None);
    assert_eq!(row.comment, "since before the file");
    assert_eq!(
        metadata.svn_at(prn("G04"), epoch("0001:001:00000")),
        Some(svn("G036"))
    );
    assert_eq!(metadata.svn_at(prn("G04"), epoch("2019:282:00000")), None);
    assert_eq!(
        metadata.decommission_epoch(svn("G036")),
        Some(epoch("2019:282:00000"))
    );

    // Second 86400 is the next midnight; day 366 exists in a leap year.
    let metadata = read(" G036 2019:193:86400 2020:366:00000 G04");
    let validity = metadata.prn_assignments()[0].validity;
    assert_eq!(validity.start(), Some(epoch("2019:194:00000")));
    assert_eq!(validity.end(), Some(epoch("2020:366:00000")));

    let cases = [
        (
            PRN_ROW.replace("2019:294:00000", "2019-294-00000"),
            "Valid_From",
        ),
        (
            PRN_ROW.replace("2019:294:00000", "2019:294: 0000"),
            "Valid_From",
        ),
        (
            PRN_ROW.replace("2019:294:00000", "2019:366:00000"),
            "Valid_From",
        ),
        (
            PRN_ROW.replace("2019:294:00000", "2019:000:00000"),
            "Valid_From",
        ),
        (
            PRN_ROW.replace("2019:294:00000", "2019:294:86401"),
            "Valid_From",
        ),
        (
            PRN_ROW.replace("2019:294:00000", "0000:001:00000"),
            "Valid_From",
        ),
        (
            PRN_ROW.replace("2019:294:00000 ", "2019:294:000000"),
            "Valid_From",
        ),
        (
            PRN_ROW.replace("0000:000:00000", "0000:000:0000 "),
            "Valid_To",
        ),
        (
            PRN_ROW.replace("0000:000:00000", "2019:294:00000"),
            "Valid_To",
        ),
        (
            PRN_ROW.replace("0000:000:00000", "2019:293:86399"),
            "Valid_To",
        ),
        (
            PRN_ROW.replace("0000:000:00000", "2019:293:86400"),
            "Valid_To",
        ),
        (
            PRN_ROW.replace("0000:000:00000 ", "2020:001:00000:"),
            "Valid_To",
        ),
        (PRN_ROW.replace("G04", "R04"), "PRN"),
        (PRN_ROW.replace("G04", "G00"), "PRN"),
        (PRN_ROW.replace("G04", "G4 "), "PRN"),
        (PRN_ROW.replace("G04", " 04"), "PRN"),
        (PRN_ROW.replace("G04 ", "G040"), "PRN"),
        (PRN_ROW.replace(" G04 ", ""), "PRN"),
        (PRN_ROW.replace(" G074", " G0 4"), "SVN"),
        (format!("{PRN_ROW}caf\u{e9}"), "line"),
    ];
    for (row, field) in cases {
        assert_eq!(field_error(block, &row), (3, block, field), "{row:?}");
    }
}

#[test]
fn value_fields_are_read_by_column() {
    let read = |block: &str, row: &str| {
        SatelliteMetadata::parse(&one_block(block, &[row])).expect("row reads")
    };
    let at = epoch("2020:001:00000");

    let block = "SATELLITE/MASS";
    assert_eq!(
        read(block, MASS_ROW)
            .mass_kg_at(svn("G074"), at)
            .map(f64::to_bits),
        Some(2161.0_f64.to_bits())
    );
    assert_eq!(read(block, MASS_ROW).masses()[0].comment, "GPS-III; [MA27]");
    assert_eq!(
        read(block, &MASS_ROW.replace(" 2161.000", "    .5   "))
            .mass_kg_at(svn("G074"), at)
            .map(f64::to_bits),
        Some(0.5_f64.to_bits())
    );
    for value in [
        "     2161",
        " 2161.0e0",
        " 2161,000",
        "-2161.000",
        "    0.000",
        "   -0.000",
        " 21 1.000",
        "+2161.000",
        " 2.61.000",
        "        .",
        "         ",
        "      NaN",
    ] {
        let row = MASS_ROW.replace(" 2161.000", value);
        assert_eq!(field_error(block, &row), (3, block, "Mass"), "{value:?}");
    }
    let row = MASS_ROW.replace(" 2161.000 ", " 2161.0005");
    assert_eq!(field_error(block, &row), (3, block, "Mass"));

    let block = "SATELLITE/TX_POWER";
    let metadata = read(block, TX_POWER_ROW);
    assert_eq!(metadata.tx_power_w_at(svn("G074"), at), Some(300));
    assert_eq!(metadata.transmit_powers()[0].comment, "GPS-III; guess");
    let silent = read(block, &TX_POWER_ROW.replace(" 300", "   0"));
    assert_eq!(silent.tx_power_w_at(svn("G074"), at), Some(0));
    let full = read(block, &TX_POWER_ROW.replace(" 300", "9999"));
    assert_eq!(full.tx_power_w_at(svn("G074"), at), Some(9999));
    for value in [" -50", " 3.0", "    ", "3 0 ", "+300", "3e2 "] {
        let row = TX_POWER_ROW.replace(" 300", value);
        assert_eq!(field_error(block, &row), (3, block, "P[W]"), "{value:?}");
    }
    let row = TX_POWER_ROW.replace(" 300 ", " 3000");
    assert_eq!(field_error(block, &row), (3, block, "P[W]"));

    let block = "SATELLITE/FREQUENCY_CHANNEL";
    let metadata = read(block, CHANNEL_ROW);
    assert_eq!(metadata.frequency_channel_at(svn("R802"), at), Some(-2));
    assert_eq!(
        metadata.frequency_channels()[0].comment,
        "[Const_161123.glo]"
    );
    for (value, channel) in [(" -7", -7), ("  0", 0), (" 24", 24), ("6  ", 6)] {
        let metadata = read(block, &CHANNEL_ROW.replace(" -2", value));
        assert_eq!(
            metadata.frequency_channel_at(svn("R802"), at),
            Some(channel),
            "{value:?}"
        );
    }
    for value in [" -8", " 25", " +1", "   ", " --", "- 2", "1.0"] {
        let row = CHANNEL_ROW.replace(" -2", value);
        assert_eq!(field_error(block, &row), (3, block, "chn"), "{value:?}");
    }

    let block = "SATELLITE/PLANE";
    let metadata = read(block, PLANE_ROW);
    let slot = &metadata.orbital_slots()[0];
    assert_eq!((slot.plane, slot.slot.as_str()), ('6', "F4"));
    let metadata = read(block, &PLANE_ROW.replace("6 F4    ", "I       "));
    let slot = &metadata.orbital_slots()[0];
    assert_eq!((slot.plane, slot.slot.as_str()), ('I', ""));
    assert_eq!(slot.comment, "[PL01] March 1, 2023");
    for (from, to, field) in [
        ("6 F4", "? F4", "P"),
        ("6 F4", "  F4", "P"),
        ("6 F4", "66F4", "P"),
        ("F4     [", "F4-EXT1[", "Slot"),
    ] {
        let row = PLANE_ROW.replace(from, to);
        assert_eq!(field_error(block, &row), (3, block, field), "{to:?}");
    }

    let block = "SATELLITE/COM";
    let metadata = read(block, COM_ROW);
    assert_eq!(
        metadata
            .center_of_mass_at(svn("E101"), at)
            .map(|position| position.map(f64::to_bits)),
        Some([-1.2058_f64, -0.6290, 0.5534].map(f64::to_bits))
    );
    assert_eq!(metadata.centers_of_mass()[0].comment, "GAL-1; [CM12]");
    for (from, to, field) in [
        ("  -1.2058", "  -1.2O58", "X"),
        ("  -0.6290", "    -6290", "Y"),
        ("   0.5534", "         ", "Z"),
        ("   0.5534 ", "   0.55345", "Z"),
        ("  -0.6290 ", "  -0.6290-", "Y"),
    ] {
        let row = COM_ROW.replace(from, to);
        assert_eq!(field_error(block, &row), (3, block, field), "{to:?}");
    }
    // A row that ends before a coordinate.
    assert_eq!(
        field_error(
            block,
            " E101 2011:294:00000 0000:000:00000   -1.2058   -0.6290"
        ),
        (3, block, "Z")
    );

    let block = "SATELLITE/ECCENTRICITY";
    let metadata = read(block, ECCENTRICITY_ROW);
    let row = &metadata.eccentricities()[0];
    assert_eq!(
        (row.svn, row.equipment.as_str()),
        (svn("E101"), "GALILEO-1")
    );
    assert_eq!(row.technique, Technique::Gnss);
    assert_eq!(
        row.position_m.map(f64::to_bits),
        [-1.206_f64, -0.629, 0.553].map(f64::to_bits)
    );
    assert_eq!(row.comment, "GAL-1; [EG04]");
    let doris = read(block, &ECCENTRICITY_ROW.replace(" P ", " D "));
    assert_eq!(doris.eccentricities()[0].technique, Technique::Doris);
    for (from, to, field) in [
        (" P ", " X ", "T"),
        (" P ", " p ", "T"),
        (" P ", "   ", "T"),
        ("GALILEO-1", "         ", "Equipment"),
        (
            "GALILEO-1            P",
            "GALILEO-1-TRANSMITTERP",
            "Equipment",
        ),
        ("  -1.2060", "  -1.2 60", "X"),
        ("   0.5530", "   0.553x", "Z"),
    ] {
        let row = ECCENTRICITY_ROW.replace(from, to);
        assert_eq!(field_error(block, &row), (3, block, field), "{to:?}");
    }
}

#[test]
fn rows_that_hold_at_the_same_time_are_rejected() {
    let later = MASS_ROW.replace("2018:357:00000", "2020:001:00000");
    assert_eq!(
        error(&one_block("SATELLITE/MASS", &[MASS_ROW, &later])),
        SatMetadataError::OverlappingValidity {
            line: 4,
            other_line: 3,
            block: "SATELLITE/MASS"
        }
    );
    // The same two rows in the other order.
    assert_eq!(
        error(&one_block("SATELLITE/MASS", &[&later, MASS_ROW])),
        SatMetadataError::OverlappingValidity {
            line: 4,
            other_line: 3,
            block: "SATELLITE/MASS"
        }
    );
    // One row ending where the next begins is not an overlap, and neither is
    // another satellite over the same time.
    let closed = MASS_ROW.replace("0000:000:00000", "2020:001:00000");
    let other = MASS_ROW.replace("G074", "G075");
    let metadata =
        SatelliteMetadata::parse(&one_block("SATELLITE/MASS", &[&closed, &later, &other]))
            .expect("rows read");
    assert_eq!(metadata.masses().len(), 3);
    // Two rows with open starts overlap.
    let open_a = MASS_ROW.replace(
        "2018:357:00000 0000:000:00000",
        "0000:000:00000 2019:001:00000",
    );
    let open_b = MASS_ROW.replace(
        "2018:357:00000 0000:000:00000",
        "0000:000:00000 2018:001:00000",
    );
    assert!(matches!(
        error(&one_block("SATELLITE/MASS", &[&open_a, &open_b])),
        SatMetadataError::OverlappingValidity {
            line: 4,
            other_line: 3,
            ..
        }
    ));

    for (block, row) in [
        ("SATELLITE/PLANE", PLANE_ROW),
        ("SATELLITE/FREQUENCY_CHANNEL", CHANNEL_ROW),
        ("SATELLITE/COM", COM_ROW),
        ("SATELLITE/TX_POWER", TX_POWER_ROW),
        ("SATELLITE/PRN", PRN_ROW),
    ] {
        assert_eq!(
            error(&one_block(block, &[row, row])),
            SatMetadataError::OverlappingValidity {
                line: 4,
                other_line: 3,
                block
            }
        );
    }
    // One satellite on two PRNs at once.
    assert_eq!(
        error(&one_block(
            "SATELLITE/PRN",
            &[
                " G036 2019:194:00000 2019:282:00000 G04",
                " G036 2019:200:00000 2019:210:00000 G10",
            ]
        )),
        SatMetadataError::OverlappingValidity {
            line: 4,
            other_line: 3,
            block: "SATELLITE/PRN"
        }
    );
    // Two satellites on one PRN at once, by one second.
    assert_eq!(
        error(&one_block(
            "SATELLITE/PRN",
            &[
                " G036 2019:194:00000 2019:282:00000 G04",
                " G075 2019:100:00000 2019:150:00000 G04",
                " G074 2019:281:86399 0000:000:00000 G04",
            ]
        )),
        SatMetadataError::OverlappingPrn {
            line: 5,
            other_line: 3,
            prn: prn("G04")
        }
    );
    // Eccentricity rows have no validity: one satellite may carry several.
    let lra = ECCENTRICITY_ROW
        .replace("GALILEO-1", "LRA_GAL_1")
        .replace(" P ", " L ");
    let metadata = SatelliteMetadata::parse(&one_block(
        "SATELLITE/ECCENTRICITY",
        &[ECCENTRICITY_ROW, &lra],
    ))
    .expect("rows read");
    assert_eq!(metadata.eccentricities_of(svn("E101")).count(), 2);
}

#[test]
fn a_file_cut_short_never_reads() {
    let text = snx_text();
    // Cut after every 97th line, and in the middle of the line after it.
    let mut offset = 0;
    for (index, line) in text.split_inclusive('\n').enumerate() {
        offset += line.len();
        if index % 97 != 0 || offset == text.len() {
            continue;
        }
        assert!(
            SatelliteMetadata::parse(&text[..offset]).is_err(),
            "line {index}"
        );
        let middle = (offset + 20).min(text.len() - 10);
        assert!(
            SatelliteMetadata::parse(&text[..middle]).is_err(),
            "byte {middle}"
        );
    }
}

/// splitmix64, so that the edits below are the same on every run.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[test]
fn edited_files_read_or_fail_without_panicking() {
    let text = snx(&[
        "+FILE/COMMENT",
        " rows of the IGS satellite metadata file",
        "-FILE/COMMENT",
        "+SATELLITE/IDENTIFIER",
        IDENTIFIER_ROW,
        " E101 2011-060A  37846 GAL-1           Launched 2011-10-21; GALILEO-PFM",
        " R802 2014-075A  40315 GLO-K1B         Launched 2014-11-30; COSMOS 2501",
        "-SATELLITE/IDENTIFIER",
        "+SATELLITE/PLANE",
        PLANE_ROW,
        "-SATELLITE/PLANE",
        "+SATELLITE/PRN",
        " G074 2019:009:00000 2019:194:00000 G04",
        " G036 2019:194:00000 2019:282:00000 G04",
        PRN_ROW,
        " R802 2016:046:52200 0000:000:00000 R09",
        "-SATELLITE/PRN",
        "+SATELLITE/FREQUENCY_CHANNEL",
        CHANNEL_ROW,
        "-SATELLITE/FREQUENCY_CHANNEL",
        "+SATELLITE/MASS",
        MASS_ROW,
        "-SATELLITE/MASS",
        "+SATELLITE/COM",
        COM_ROW,
        "-SATELLITE/COM",
        "+SATELLITE/ECCENTRICITY",
        ECCENTRICITY_ROW,
        "-SATELLITE/ECCENTRICITY",
        "+SATELLITE/TX_POWER",
        TX_POWER_ROW,
        "-SATELLITE/TX_POWER",
    ]);
    let metadata = SatelliteMetadata::parse(&text).expect("the unedited text reads");
    assert_eq!(metadata.satellites_at(epoch("2020:001:00000")).len(), 2);

    const REPLACEMENTS: &[u8] = b" \n\r\t0123456789:-+.*%GRECJISXPLD_/\x00\x7f\xc3\xa9";
    let mut rng = SplitMix64(0x5A7E_11A7_E0DA_7A00);
    let mut read = 0;
    for _ in 0..20_000 {
        let mut bytes = text.clone().into_bytes();
        for _ in 0..=(rng.next() % 3) {
            let at = (rng.next() % bytes.len() as u64) as usize;
            match rng.next() % 4 {
                0 => {
                    bytes.remove(at);
                }
                1 => {
                    let byte = REPLACEMENTS[(rng.next() % REPLACEMENTS.len() as u64) as usize];
                    bytes.insert(at, byte);
                }
                _ => {
                    bytes[at] = REPLACEMENTS[(rng.next() % REPLACEMENTS.len() as u64) as usize];
                }
            }
        }
        let edited = String::from_utf8_lossy(&bytes);
        let Ok(metadata) = SatelliteMetadata::parse(&edited) else {
            continue;
        };
        read += 1;
        // A file that reads answers every lookup, with at most one satellite
        // on a PRN at any epoch a row begins or ends.
        for row in metadata.prn_assignments() {
            for bound in [row.validity.start(), row.validity.end()]
                .into_iter()
                .flatten()
            {
                let holders = metadata
                    .prn_assignments()
                    .iter()
                    .filter(|other| other.prn == row.prn && other.validity.contains(bound))
                    .count();
                assert!(holders <= 1, "{edited}");
                let _ = metadata.satellites_at(bound);
            }
        }
        let _ = metadata.prn_reassignments(epoch("0001:001:00000"), epoch("9999:365:00000"));
        for system in [GnssSystem::Gps, GnssSystem::Glonass, GnssSystem::Galileo] {
            let _ = from_sat_metadata_at(system, &metadata, epoch("2020:001:00000"));
        }
    }
    // Most single edits land in a comment or leave a row well formed.
    assert!(read > 1_000, "{read} edited texts read");
}

#[test]
fn footer_rejects_trailing_non_space_text() {
    let base =
        format!("{HEADER}\n+SATELLITE/IDENTIFIER\n{IDENTIFIER_ROW}\n-SATELLITE/IDENTIFIER\n");
    // Space-padded footer matches 80-column IGS SINEX files.
    assert!(SatelliteMetadata::parse(&format!("{base}%ENDSNX          \n")).is_ok());
    for bad in ["%ENDSNXGARBAGE", "%ENDSNX extra", "%ENDSNX\t"] {
        assert_eq!(
            error(&format!("{base}{bad}\n")),
            SatMetadataError::UnexpectedControlLine { line: 5 },
            "{bad:?}"
        );
    }
}

#[test]
fn consistency_checks_preserve_earliest_line_and_avoid_quadratic_cost() {
    // An interval that spans multiple earlier disjoint intervals reports the
    // earliest overlapping line in file order.
    let overlapping = snx(&[
        "+SATELLITE/PRN",
        " G074 2020:010:00000 2020:020:00000 G04",
        " G074 2020:030:00000 2020:040:00000 G04",
        " G074 2020:001:00000 2020:050:00000 G04",
        "-SATELLITE/PRN",
    ]);
    assert_eq!(
        error(&overlapping),
        SatMetadataError::OverlappingValidity {
            line: 5,
            other_line: 3,
            block: "SATELLITE/PRN",
        }
    );

    // When a later identifier repeats a SatCat from line 3 and an SVN from
    // line 4, the earlier line (3) is reported first.
    let multi_dup = snx(&[
        "+SATELLITE/IDENTIFIER",
        " G001 1978-020A  10684 GPS-I",
        " G002 1978-047A  10893 GPS-I",
        " G002 1979-001A  10684 GPS-I",
        "-SATELLITE/IDENTIFIER",
    ]);
    assert_eq!(
        error(&multi_dup),
        SatMetadataError::DuplicateIdentifier {
            line: 5,
            other_line: 3,
            field: "SatCat",
        }
    );

    // 5,000 non-overlapping rows for one satellite/PRN (~195 KB) must parse
    // well below the quadratic ~4.5 s runtime.
    let mut text = format!("{HEADER}\n+SATELLITE/PRN\n");
    for i in 0..5_000u32 {
        let day = (i % 365) + 1;
        let yr = 1980 + (i / 365);
        text.push_str(&format!(
            " G001 {yr:04}:{day:03}:00000 {yr:04}:{day:03}:43200 G01\n"
        ));
    }
    text.push_str("-SATELLITE/PRN\n%ENDSNX\n");
    let start = std::time::Instant::now();
    let parsed = SatelliteMetadata::parse(&text).expect("5,000 disjoint PRN rows parse");
    let elapsed = start.elapsed();
    assert_eq!(parsed.prn_assignments().len(), 5_000);
    assert!(
        elapsed.as_secs_f64() < 1.5,
        "5,000 disjoint PRN rows took {elapsed:?}"
    );
}
