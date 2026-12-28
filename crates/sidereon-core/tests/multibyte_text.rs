//! Text with characters of more than one byte at every position is read or
//! refused, never sliced inside a character.

use std::panic::{catch_unwind, AssertUnwindSafe};

use sidereon_core::antex::Antex;
use sidereon_core::astro::forces::icgem::IcgemGravityField;
use sidereon_core::astro::sgp4::{parse_tle_file_with_policy, OpsMode, Satellite};
use sidereon_core::astro::time::eop::{
    parse_eop_14_c04, parse_eop_20_c04, parse_finals2000a, parse_finals_iau1980,
    parse_iers_leap_second_dat, parse_leap_seconds_list, parse_tai_utc_dat,
};
use sidereon_core::astro::time::iso8601::{Iso8601DateTime, Iso8601Options};
use sidereon_core::astro::time::{Instant, TimeScale};
use sidereon_core::astro::{cdm, oem, omm, opm, space_weather, tdm, tle};
use sidereon_core::atmosphere::Ionex;
use sidereon_core::bias::{BiasEpoch, BiasSet};
use sidereon_core::data::{
    newest_published_product, parse_archive_listing, parse_celestrak_gp_response,
    parse_skadi_tile_id, AnalysisCenter, CelestrakGpFormat, ProductType, PublishedObject,
};
use sidereon_core::ephemeris::Sp3;
use sidereon_core::geoid::GeoidGrid;
use sidereon_core::gnss_almanac::{AlmanacError, GnssAlmanac};
use sidereon_core::igs_erp::IgsErpFile;
use sidereon_core::nmea::{
    parse_message, parse_nmea_str, parse_sentence, NmeaCoordinate, NmeaDate, NmeaTime,
};
use sidereon_core::ntrip::parse_sourcetable;
use sidereon_core::rinex::{clock::RinexClock, crinex, nav, observations::RinexObs};
use sidereon_core::sat_metadata::{MetadataEpoch, SatelliteMetadata, Svn};
use sidereon_core::sbas::{parse_ems_log, parse_rtklib_log, SbasLogOptions};
use sidereon_core::tides::parse_ocean_loading_blq_blocks;
use sidereon_core::GnssSatelliteId;

/// The error of `AlmanacError::MalformedLine` for a label no field has.
const UNKNOWN_LABEL: &str = "unrecognized YUMA field label";

fn reference() -> Instant {
    Instant::from_nanos(TimeScale::Gpst, 820_000_000_000_000_000)
}

/// The first `count` lines of a fixture.
fn head(text: &str, count: usize) -> String {
    text.split_inclusive('\n').take(count).collect()
}

/// Calls `read` with `text` changed at each character: a two-byte character
/// inserted, and characters of two and three bytes in place of as many bytes,
/// which leaves the columns after them where they were.
fn check<T>(name: &str, text: &str, read: impl Fn(&str) -> T) {
    let run = |text: &str, at: usize| {
        let result = catch_unwind(AssertUnwindSafe(|| {
            read(text);
        }));
        assert!(
            result.is_ok(),
            "{name}: panic with a character at byte {at}"
        );
    };
    run(text, 0);
    let mut changed = String::with_capacity(text.len() + 2);
    for at in (0..=text.len()).filter(|&at| text.is_char_boundary(at)) {
        for (character, replaced) in [("é", 0), ("é", 2), ("€", 3)] {
            let Some(rest) = text.get(at + replaced..) else {
                continue;
            };
            changed.clear();
            changed.push_str(&text[..at]);
            changed.push_str(character);
            changed.push_str(rest);
            run(&changed, at);
        }
    }
}

macro_rules! fixture {
    ($path:literal) => {
        include_str!(concat!("fixtures/", $path))
    };
}

#[test]
fn almanac_labels_and_values() {
    let error = GnssAlmanac::parse_yuma("éé: 1\n", reference()).unwrap_err();
    assert!(
        matches!(error, AlmanacError::MalformedLine { line: 1, reason } if reason == UNKNOWN_LABEL),
        "{error:?}"
    );
    let yuma = head(fixture!("gnss_almanac/navcen_2026_w402.alm"), 30);
    check("YUMA", &yuma, |text| {
        GnssAlmanac::parse_yuma(text, reference())
    });
    let sem = head(fixture!("gnss_almanac/navcen_2026_w402.al3"), 22);
    check("SEM", &sem, |text| {
        GnssAlmanac::parse_sem(text, reference())
    });
}

#[test]
fn nmea_sentences_and_fields() {
    let log = fixture!("nmea/gpsd_325_excerpt.nmea");
    check("NMEA log", log, parse_nmea_str);
    for line in log.lines() {
        check("NMEA sentence", line, parse_sentence);
        check("NMEA message", line, parse_message);
    }
    check("NMEA time", "123519.25", NmeaTime::parse);
    check("NMEA date", "230394", NmeaDate::parse_rmc);
    check("NMEA latitude", "4807.038", |text| {
        NmeaCoordinate::parse(text, "N", true)
    });
    check("NMEA longitude", "01131.000", |text| {
        NmeaCoordinate::parse(text, "E", false)
    });
}

#[test]
fn rinex_files() {
    for text in [
        fixture!("rinex_nav_modern/navic.rnx"),
        fixture!("nav/BRDC00GOP_R_20210010000_01D_MN.rnx"),
        &head(fixture!("rinex_nav_modern/beidou.rnx"), 40),
    ] {
        check("RINEX NAV", text, |text| {
            let _ = nav::parse_nav(text);
            let _ = nav::parse_nav_lenient(text);
            let _ = nav::parse_nav_file(text);
            let _ = nav::parse_glonass(text);
            let _ = nav::parse_sbas(text);
            let _ = nav::parse_iono_corrections(text);
            let _ = nav::parse_leap_seconds(text);
        });
    }
    for text in [
        fixture!("obs/fractional_gaps.rnx"),
        fixture!("obs/crinex_flag_state_v2.rnx"),
        fixture!("obs/crinex_flag_state_v3.rnx"),
    ] {
        check("RINEX OBS", text, RinexObs::parse);
        check("CRINEX writer", text, crinex::encode_crinex);
    }
    for text in [
        fixture!("obs/crinex_blank_letters_v2.crx"),
        fixture!("obs/crinex_event_clocks_v3.crx"),
        fixture!("obs/crinex_clock_picoseconds_v4.crx"),
    ] {
        check("CRINEX", text, crinex::decode);
    }
    for text in [
        fixture!("clk/lossless/rinex_clock300_table_a18.clk"),
        fixture!("clk/lossless/rinex_clock304_table_a18.clk"),
        fixture!("clk/lossless/rinex_clock304_table_a17.clk"),
    ] {
        check("RINEX CLK", text, |text| {
            let _ = RinexClock::parse(text);
            let _ = RinexClock::parse_lossy(text);
        });
    }
}

#[test]
fn product_files() {
    let sp3 = fixture!("sp3/COD0OPSFIN_20250151030_03H_15M_ORB_G04.SP3");
    check("SP3", sp3, Sp3::parse_str);
    check(
        "IONEX",
        fixture!("ionex/spec_example_3d.inx"),
        Ionex::parse_str,
    );
    check(
        "ANTEX",
        fixture!("antex/igs20_block_i_g03_trim.atx"),
        Antex::parse,
    );
    let bias = String::from_utf8_lossy(include_bytes!("fixtures/bias/made_up_osb_202606.bia"));
    let bias: String = bias
        .split_inclusive('\n')
        .filter(|line| line.is_ascii())
        .take(80)
        .collect();
    check("Bias-SINEX", &bias, |text| {
        BiasSet::parse_bias_sinex(text.as_bytes())
    });
    check("bias epoch", "2024:035:00000", BiasEpoch::parse_sinex);
    let metadata = sat_metadata_excerpt();
    check("satellite metadata", &metadata, SatelliteMetadata::parse);
    check("SVN", "G063", |text| text.parse::<Svn>());
    check("metadata epoch", "2011:197:00000", |text| {
        text.parse::<MetadataEpoch>()
    });
    check("satellite", "G05", |text| text.parse::<GnssSatelliteId>());
    let erp = fixture!("igs_erp/IGS0OPSFIN_20240350000_07D_01D_ERP.ERP");
    check("ERP", erp, IgsErpFile::parse);
    let grid = "# grid\n0 0 1 1 2 2\n1.5 2.5\n3.5 4.5\n";
    check("geoid text", grid, GeoidGrid::from_text);
    for text in [
        fixture!("geoid/colfftwg2020_dms_window.isg"),
        fixture!("geoid/qgeoidcol2023_deg_window.isg"),
    ] {
        check("ISG", text, |text| GeoidGrid::from_isg(text.as_bytes()));
    }
    let blq = fixture!("zim2_ocean_loading.blq");
    check("BLQ", blq, parse_ocean_loading_blq_blocks);
    let field = fixture!("icgem/synthetic_icgem1.gfc");
    check("ICGEM", field, IcgemGravityField::parse);
}

/// The opening lines of every block of the metadata file.
fn sat_metadata_excerpt() -> String {
    let mut excerpt = String::new();
    let mut in_block = 0;
    for line in fixture!("sat_metadata/igs_satellite_metadata.snx").split_inclusive('\n') {
        if line.starts_with(['+', '-', '%']) {
            in_block = 0;
        }
        if in_block < 5 {
            excerpt.push_str(line);
        }
        in_block += 1;
    }
    excerpt
}

#[test]
fn sbas_and_sourcetable_lines() {
    let novatel = "\
#RAWWAASFRAMEA,COM1,0,77.5,SATTIME,2360,259200.000,00000000,58e4,1984;62,120,2,\
5308DFFC010005FFC00DFFC009FFDFFC001FFDFFDFFFBABBBBBB9BBB80*868ad9c9
$FRMA,1336,259200.0,120,0,0,5308DFFC010005FFC00DFFC009FFDFFC001FFDFFDFFFBABBBBBB9BBB80*4E
";
    let rtklib = "1336 259200 120 2 : 5308DFFC010005FFC00DFFC009FFDFFC001FFDFFDFFFBABBBBBB9BBB80\n";
    let ems = fixture!("sbas_ems/glab_ems_format_example.ems");
    for text in [novatel, rtklib, ems] {
        check("SBAS log", text, |text| {
            let _ = parse_ems_log(text, SbasLogOptions::default());
            let _ = parse_rtklib_log(text, SbasLogOptions::default());
        });
    }
    let table = "\
STR;MOUNT;ID;RTCM 3;1004(1);2;GPS;NET;USA;40.1;-105.2;1;0;gen;none;B;N;9600;misc\r
CAS;caster;2101;ID;OP;0;USA;40.1;-105.2;0.0.0.0;0;misc\r
NET;NET;OP;B;N;http://a;http://b;c;misc\r
ENDSOURCETABLE\r
";
    check("sourcetable", table, parse_sourcetable);
}

#[test]
fn earth_orientation_and_space_weather_tables() {
    type Read = fn(&[u8]) -> bool;
    let tables: [(&str, &str, Read); 7] = [
        ("C04 20", fixture!("eop/eopc04_20_excerpt.txt"), |b| {
            parse_eop_20_c04(b).is_ok()
        }),
        (
            "C04 14",
            fixture!("eop/eopc04_14_iau2000_excerpt.txt"),
            |b| parse_eop_14_c04(b).is_ok(),
        ),
        (
            "finals2000A",
            fixture!("eop/finals2000A_daily_excerpt.txt"),
            |b| parse_finals2000a(b).is_ok(),
        ),
        ("finals", fixture!("eop/finals_iau1980_excerpt.txt"), |b| {
            parse_finals_iau1980(b).is_ok()
        }),
        (
            "leap-seconds.list",
            fixture!("eop/nist_leap-seconds_expired.list"),
            |b| parse_leap_seconds_list(b).is_ok(),
        ),
        ("Leap_Second.dat", fixture!("eop/Leap_Second.dat"), |b| {
            parse_iers_leap_second_dat(b).is_ok()
        }),
        ("tai-utc.dat", fixture!("eop/tai-utc.dat"), |b| {
            parse_tai_utc_dat(b).is_ok()
        }),
    ];
    for (name, text, read) in tables {
        assert!(read(text.as_bytes()), "{name}");
        check(name, &head(text, 45), |text| read(text.as_bytes()));
    }
    let csv = fixture!("space_weather/SW-All-20260702-trim.csv");
    check("space weather CSV", csv, |text| {
        space_weather::parse(text.as_bytes())
    });
    let txt = fixture!("space_weather/SW-All-20260702-trim.txt");
    check("space weather text", txt, |text| {
        space_weather::parse(text.as_bytes())
    });
}

#[test]
fn orbit_data_messages() {
    check(
        "CDM KVN",
        fixture!("cdm/ccsds_example2.kvn"),
        cdm::parse_kvn,
    );
    check(
        "CDM XML",
        fixture!("cdm/ccsds_example2.xml"),
        cdm::parse_xml,
    );
    check("OEM KVN", fixture!("oem/gps.kvn"), oem::parse_kvn);
    check("OEM XML", fixture!("oem/gps.xml"), oem::parse_xml);
    check("OPM KVN", fixture!("opm/osprey.kvn"), opm::parse_kvn);
    check("OPM XML", fixture!("opm/osprey.xml"), opm::parse_xml);
    let tdm = "\
CCSDS_TDM_VERS = 2.0
CREATION_DATE = 2005-160T20:15:00Z
ORIGINATOR = NASA
META_START
TIME_SYSTEM = UTC
PARTICIPANT_1 = DSS-25
PARTICIPANT_2 = yyyy-nnnA
MODE = SEQUENTIAL
PATH = 2,1
META_STOP
DATA_START
TRANSMIT_FREQ_2 = 2005-159T17:41:00 32023442781.733
RECEIVE_FREQ_1 = 2005-159T17:41:00 32021034790.7265
DATA_STOP
";
    assert!(tdm::parse_kvn(tdm).is_ok());
    check("TDM KVN", tdm, tdm::parse_kvn);
}

#[test]
fn element_sets_and_catalog_responses() {
    let elements = fixture!("omm/25544.tle");
    let mut lines = elements.lines().skip(1);
    let (line1, line2) = (lines.next().unwrap(), lines.next().unwrap());
    check("TLE line 1", line1, |text| tle::parse(text, line2));
    check("TLE line 2", line2, |text| tle::parse(line1, text));
    check("TLE satellite", elements, Satellite::from_3line);
    check("TLE file", elements, |text| {
        parse_tle_file_with_policy(text, OpsMode::Improved, tle::TlePolicy::Lenient)
    });
    check("catalog number", "25544", tle::decode_catalog_number);
    check("TLE checksum", line1, tle::line_checksum);

    let kvn = fixture!("omm/25544.kvn");
    let xml = fixture!("omm/25544.xml");
    let record = omm::parse(kvn).unwrap();
    let json = omm::encode_json(&record).unwrap();
    let csv = omm::encode_csv(std::slice::from_ref(&record)).unwrap();
    for text in [kvn, xml, &json, &csv] {
        check("OMM", text, omm::parse);
    }
    check("OMM epoch", "2026-06-17T04:32:51.945", omm::parse_epoch);
    for (text, format) in [
        (elements, CelestrakGpFormat::Tle),
        (elements, CelestrakGpFormat::ThreeLine),
        (elements, CelestrakGpFormat::TwoLine),
        (xml, CelestrakGpFormat::Xml),
        (kvn, CelestrakGpFormat::Kvn),
        (&json, CelestrakGpFormat::Json),
        (&csv, CelestrakGpFormat::Csv),
        (
            "GP data has not updated since your last successful download of GROUP=gps at \
             2026-06-17 04:32:51 UTC.",
            CelestrakGpFormat::Tle,
        ),
    ] {
        check("GP response", text, |text| {
            parse_celestrak_gp_response(text.as_bytes(), format)
        });
    }
}

#[test]
fn archive_listings_and_names() {
    let newest = |path: &str| {
        newest_published_product(
            AnalysisCenter::GfzUlt,
            ProductType::Sp3,
            &[PublishedObject {
                path: path.to_string(),
                observed_at: None,
            }],
        )
    };
    let name = "GFZ0OPSULT_20262150300_02D_05M_ORB.SP3.gz";
    assert!(newest(name).unwrap().is_some());
    check("published name", name, newest);
    for text in [
        &head(fixture!("listings/gfz-ultra-w2430-20260804.html"), 16),
        &head(fixture!("listings/whu-mgex-2430-20260804.txt"), 6),
        &head(fixture!("listings/aiub-code-legacy-20260923.csv"), 6),
    ] {
        check("listing", text, parse_archive_listing);
    }
    check("tile", "N47E008", parse_skadi_tile_id);
    for text in ["2026-06-17T12:34:56.5+01:00", "2026-168T12:34:56Z"] {
        check("ISO 8601", text, |text| {
            Iso8601DateTime::parse(text, TimeScale::Utc, Iso8601Options::default())
        });
    }
}
