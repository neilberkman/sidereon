//! Parser unit + property tests for the SP3-c / SP3-d reader.
//!
//! Covers encode and parse cycles, missing values, epoch boundaries, flags, and unit
//! conversion.
//!
//! SP3 fixture provenance (all under `tests/fixtures/sp3/`):
//!
//!   * `GRG0MGXFIN_20201760000_01D_15M_ORB.SP3` (+ `.gz`): IGS MGEX final combined
//!     precise orbit+clock, AC CNES/CLS/GRGS, SP3-c, 2020 DOY 176 (GPS week 2111),
//!     96 epochs at 900 s, 75 sats (GPS/GLONASS/Galileo). From
//!     `https://raw.githubusercontent.com/nav-solutions/data/main/SP3/C/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3.gz`
//!     (redistributes the public IGS product; original CDDIS/IGS MGEX). gz 198894 B
//!     sha256 1787c5922d54c38bff1fae2e9c9a32fd8bb401419d0643cf0dbe934d9a720cc7;
//!     decompressed 443618 B sha256
//!     e123cedd659bf83eadaf40aa3845d58457e1f2596ffbd196de433a79898cffab.
//!   * `GAP_G01_20201760000_15M.sp3`: derived from the GRG product by removing
//!     G01's position records for the contiguous block 07:30..10:00 (~2.5 h gap);
//!     all other sats and the header verbatim, no values altered. Proves the
//!     Lagrange window never interpolates across a gap.
//!   * `degenerate_coincident_5sat.sp3`: hand-authored (no external source), valid
//!     SP3-c with five GPS sats (G01-G05) at identical ECEF (26560,0,0) km, zero
//!     clock, eleven 15-min epochs. Rank-deficient geometry; proves graceful degrade
//!     (position with no DOP, no panic).
//!   * `GBM0MGXRAP_20201770000_01D_05M_ORB.SP3`: GFZ rapid MGEX, 2020 DOY 177,
//!     5-min, 122 sats incl. BeiDou C01-C60. From
//!     `ftp://ftp.gfz-potsdam.de/pub/GNSS/products/mgex/2111/GBM0MGXRAP_20201770000_01D_05M_ORB.SP3.gz`
//!     (gz sha256 51971877df4b4bb6c43bb13ff5c850752100d38048526d6bf39ecd98b54aaf27).
//!     The committed GRG product carries no BeiDou; GBM is the BeiDou physical
//!     anchor. Full day not vendored into the crate; trims below are committed.
//!   * `GBM0MGXRAP_20201770000_01D_05M_ORB_120epoch.sp3`: the first 24 SP3
//!     epochs (00:00..01:55), which span the first 120 observation epochs of the
//!     30 s real-arc fixtures (243328 B sha256
//!     769e61ab9153cac0c9103df1b1721cda8a8e04457188b862a5f63c431ca3cba2); no values
//!     altered.
//!   * `GBM_BDS_C21_C08_trim.sp3`: header + position records for BeiDou C21 (MEO)
//!     and C08 (IGSO) across all 288 epochs, other sats dropped (72293 B sha256
//!     f77d83a0da91e7112c2890ba7aae29326b8c621cfee58ac18e4243d86e40238b); the
//!     BeiDou drift gate for the reduced-orbit eccentric_secular model.
//!   * `IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3`: IGS official combined final
//!     (GPS-only legacy combination), SP3-c, frame IGc20, 15-min, 2026 DOY 120 (GPS
//!     week 2416), 11 epochs 09:45..12:15, all 31 GPS sats verbatim. From Wuhan
//!     University IGS mirror
//!     `ftp://igs.gnsswhu.cn/pub/gps/products/2416/IGS0OPSFIN_20261200000_01D_15M_ORB.SP3.gz`
//!     (also BKG `https://igs.bkg.bund.de/root_ftp/IGS/products/2416/`). Used as the
//!     multi-center combine oracle (see `combine.rs`) and by
//!     `sp3_bodies_python_fixture.rs`/`rtklib_oracles.rs`.

use super::*;

/// A minimal but standards-shaped SP3-c position+clock file with two GPS sats,
/// two epochs, a missing-orbit record, a bad-clock record, and assorted flags.
const SP3C_FILE: &str = "\
#cP2020  6 24  0  0  0.00000000       2 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    2   G01G02  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FIXTURE
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
PG02  -1234.567890   2345.678901  -3456.789012 999999.999999
*  2020  6 24  0 15  0.00000000
PG01  15100.000000 -20100.000000   5100.000000   -987.654321              E
PG02      0.000000      0.000000      0.000000    100.000000
EOF
";

/// The same shape as [`SP3C_FILE`] on a day whose epochs are *not* a whole
/// number of minutes past midnight: J2000 plus eleven seconds, and the epoch a
/// quarter of an hour after it.
///
/// A fraction of a day carries 53 bits and a day holds 8.64e12 ticks of the
/// `F11.8` seconds field, so an epoch like this one scales to 4321099999999.9995
/// ticks - a legitimate epoch, read from a file, whose tick count is not a whole
/// number. Nothing about it may be rounded, tightened, or refused.
const SP3C_FRACTIONAL_EPOCH_FILE: &str = "\
#cP2000  1  1 12  0 11.00000000       2 ORBIT IGS14 FIT  TST
## 1042 561611.00000000   900.00000000 51544 0.5001273148148
+    2   G01G02  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FRACTIONAL EPOCH FIXTURE
*  2000  1  1 12  0 11.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
PG02  -1234.567890   2345.678901  -3456.789012    -98.765432
*  2000  1  1 12 15 11.00000000
PG01  15100.000000 -20100.000000   5100.000000   -987.654321
PG02  -1334.567890   2445.678901  -3556.789012    -99.765432
EOF
";

/// A minimal SP3-d multi-GNSS file with position+velocity records, GPS +
/// Galileo + BeiDou, and predicted/maneuver flags.
const SP3D_FILE: &str = "\
#dV2022  1  2  3  4  5.00000000       1 ORBIT IGS20 FIT  TST
## 2191 270245.00000000   300.00000000 59581 0.1281597222222
+    3   G05E11C30  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-d FIXTURE
*  2022  1  2  3  4  5.00000000
PG05  10000.000000  20000.000000  30000.000000    -50.000000
VG05  10000.000000 -20000.000000  30000.000000      1.000000
PE11 -11111.111111  22222.222222 -33333.333333    250.000000                   P
VE11  -5000.000000   5000.000000  -5000.000000      2.500000
PC30   1000.000000   2000.000000   3000.000000    -10.000000                  MP
VC30   1234.000000   5678.000000   9012.000000     -1.000000
EOF
";

fn id(sys: GnssSystem, prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(sys, prn).expect("valid satellite id")
}

fn assert_parse_error_contains(text: &str, needle: &str) {
    let err = Sp3::parse(text.as_bytes()).unwrap_err();
    assert!(
        matches!(err, Error::Parse(ref m) if m.contains(needle)),
        "expected parse error containing {needle:?}; got {err:?}"
    );
}

#[test]
fn parses_sp3c_header() {
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).expect("parse SP3-c");
    let h = &sp3.header;
    assert_eq!(h.version, Sp3Version::C);
    assert_eq!(h.data_type, Sp3DataType::Position);
    assert_eq!(h.num_epochs, 2);
    assert_eq!(h.data_used.as_deref(), Some("ORBIT"));
    assert_eq!(h.coordinate_system, "IGS14");
    assert_eq!(h.orbit_type, "FIT");
    assert_eq!(h.agency, "TST");
    assert_eq!(h.gnss_week, 2111);
    assert_eq!(h.seconds_of_week, 432000.0);
    assert_eq!(h.epoch_interval_s, 900.0);
    assert_eq!(h.mjd, 59024);
    assert_eq!(h.file_type.as_deref(), Some("G"));
    assert_eq!(h.time_system, Sp3TimeSystem::Gps);
    assert_eq!(h.time_scale, TimeScale::Gpst);
    assert_eq!(h.pos_vel_base, Some(1.25));
    assert_eq!(h.clock_rate_base, Some(1.025));
    assert_eq!(
        h.satellites,
        vec![id(GnssSystem::Gps, 1), id(GnssSystem::Gps, 2)]
    );
    assert_eq!(h.satellite_accuracy_codes, vec![0, 0]);
    assert_eq!(sp3.epoch_count(), 2);
    assert_eq!(sp3.comments, vec!["TEST SP3-c FIXTURE".to_string()]);
}

#[test]
fn parses_sp3c_position_and_clock_units() {
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    let st = sp3.state(id(GnssSystem::Gps, 1), 0).unwrap();
    // km -> m is a single *1000 multiply.
    assert_eq!(st.position.x_m, 15000.000000 * 1_000.0);
    assert_eq!(st.position.y_m, -20000.000000 * 1_000.0);
    assert_eq!(st.position.z_m, 5000.000000 * 1_000.0);
    // us -> s is a single *1e-6 multiply.
    assert_eq!(st.clock_s, Some(123.456789 * 1.0e-6));
    assert!(st.velocity.is_none());
    assert!(st.clock_rate_s_s.is_none());
    assert_eq!(st.flags, Sp3Flags::default());
}

#[test]
fn missing_clock_sentinel_is_none_but_position_kept() {
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    // G02 epoch 0 has a valid position but the 999999.999999 bad-clock sentinel.
    let st = sp3.state(id(GnssSystem::Gps, 2), 0).unwrap();
    assert_eq!(st.position.x_m, -1234.567890 * 1_000.0);
    assert_eq!(st.clock_s, None, "bad-clock sentinel must surface as None");
}

#[test]
fn missing_position_record_is_dropped() {
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    // G02 epoch 1 is the all-zero (missing-orbit) sentinel: no state recorded.
    let err = sp3.state(id(GnssSystem::Gps, 2), 1).unwrap_err();
    assert_eq!(err, Error::UnknownSatellite(id(GnssSystem::Gps, 2)));
    // G01 at the same epoch is still present.
    assert!(sp3.state(id(GnssSystem::Gps, 1), 1).is_ok());
}

#[test]
fn clock_event_flag_parsed() {
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    let st = sp3.state(id(GnssSystem::Gps, 1), 1).unwrap();
    assert!(st.flags.clock_event, "E flag in clock-event column");
    assert!(!st.flags.orbit_predicted);
    assert_eq!(st.clock_s, Some(-987.654321 * 1.0e-6));
}

#[test]
fn parses_sp3d_multignss_velocity() {
    let sp3 = Sp3::parse(SP3D_FILE.as_bytes()).expect("parse SP3-d");
    assert_eq!(sp3.header.version, Sp3Version::D);
    assert_eq!(sp3.header.data_type, Sp3DataType::Velocity);
    assert_eq!(
        sp3.header.satellites,
        vec![
            id(GnssSystem::Gps, 5),
            id(GnssSystem::Galileo, 11),
            id(GnssSystem::BeiDou, 30),
        ]
    );

    // GPS sat: position + velocity, distinct per-axis (guards the refs/sp3
    // X/Y axis bug).
    let g = sp3.state(id(GnssSystem::Gps, 5), 0).unwrap();
    assert_eq!(g.position.x_m, 10000.0 * 1_000.0);
    let v = g.velocity.expect("velocity present");
    // dm/s -> m/s is *0.1, and each axis is read independently.
    assert_eq!(v.vx_m_s, 10000.0 * 0.1);
    assert_eq!(v.vy_m_s, -20000.0 * 0.1);
    assert_eq!(v.vz_m_s, 30000.0 * 0.1);
    assert_ne!(v.vx_m_s, v.vy_m_s, "X and Y velocity must not be aliased");
    // clock-rate: 1e-4 us/s field -> s/s is *1e-10.
    assert_eq!(g.clock_rate_s_s, Some(1.0 * 1.0e-10));
}

#[test]
fn predicted_and_maneuver_flags_sp3d() {
    let sp3 = Sp3::parse(SP3D_FILE.as_bytes()).unwrap();
    let e = sp3.state(id(GnssSystem::Galileo, 11), 0).unwrap();
    assert!(e.flags.orbit_predicted, "trailing P = predicted orbit");
    let c = sp3.state(id(GnssSystem::BeiDou, 30), 0).unwrap();
    assert!(c.flags.maneuver, "M = maneuver");
    assert!(c.flags.orbit_predicted, "P after M = predicted orbit");
}

#[test]
fn prediction_summary_uses_record_flags_for_the_observed_boundary() {
    let flagged = SP3C_FILE.replace(
        "PG01  15100.000000 -20100.000000   5100.000000   -987.654321              E",
        "PG01  15100.000000 -20100.000000   5100.000000   -987.654321                   P",
    );
    let sp3 = Sp3::parse(flagged.as_bytes()).unwrap();
    let summary = sp3.prediction_summary();

    assert_eq!(summary.epochs.len(), 2);
    assert!(summary.epochs[0].is_observed());
    assert_eq!(
        summary.epochs[1].orbit_predicted_satellites,
        vec![id(GnssSystem::Gps, 1)]
    );
    assert_eq!(summary.observed_through, Some(sp3.epochs[0]));
}

#[test]
fn prediction_summary_marks_a_final_product_fully_observed() {
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    let summary = sp3.prediction_summary();

    assert!(summary.epochs.iter().all(Sp3EpochPrediction::is_observed));
    assert_eq!(summary.observed_through, sp3.epochs.last().copied());
}

#[test]
fn epoch_index_out_of_range_errors() {
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    assert_eq!(
        sp3.state(id(GnssSystem::Gps, 1), 99),
        Err(Error::EpochOutOfRange)
    );
    assert!(sp3.states_at(99).is_err());
}

#[test]
fn epoch_julian_split_is_consistent() {
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    // 2020-06-24 00:00:00 -> the day boundary should be on a *.5 JD whole, and
    // the second epoch is 900 s = 0.625 hours later, i.e. fraction differs by
    // exactly 900/86400.
    let e0 = sp3.epochs[0].julian_date().unwrap();
    let e1 = sp3.epochs[1].julian_date().unwrap();
    assert_eq!(e0.jd_whole, e1.jd_whole, "same civil day");
    assert_eq!(
        e1.fraction - e0.fraction,
        900.0 / crate::constants::SECONDS_PER_DAY
    );
    // 2020-06-24 is JD 2459024.5 at midnight.
    assert_eq!(e0.jd_whole + e0.fraction, 2_459_024.5);
}

// --- Boundary / malformed-input tests ------------------------------------

#[test]
fn missing_header_line1_errors() {
    let no_h1 = "\
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
EOF
";
    let err = Sp3::parse(no_h1.as_bytes()).unwrap_err();
    assert!(matches!(err, Error::Parse(_)));
}

#[test]
fn missing_header_line2_errors() {
    let no_h2 = "\
#cP2020  6 24  0  0  0.00000000      2 ORBIT IGS14 FIT  TST
EOF
";
    let err = Sp3::parse(no_h2.as_bytes()).unwrap_err();
    assert!(matches!(err, Error::Parse(_)));
}

#[test]
fn missing_pc_descriptor_errors_for_sp3c() {
    // SP3-c with NO %c line at all: the time system is unknown and MUST NOT
    // silently default to GPST. finish() rejects it.
    let no_pc = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
EOF
";
    let err = Sp3::parse(no_pc.as_bytes()).unwrap_err();
    assert!(
        matches!(err, Error::Parse(ref m) if m.contains("time system")),
        "missing %c must error, not default to GPST; got {err:?}"
    );
}

#[test]
fn short_pc_descriptor_errors_for_sp3c() {
    // SP3-c with a %c line too short to carry the time-system field: error,
    // never a GPST fallback.
    let short_pc = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G
EOF
";
    let err = Sp3::parse(short_pc.as_bytes()).unwrap_err();
    assert!(
        matches!(err, Error::Parse(ref m) if m.contains("too short")),
        "short %c must error; got {err:?}"
    );
}

#[test]
fn blank_pc_time_system_errors_for_sp3c() {
    // SP3-c %c line long enough but with a blank time-system field (cols 9-12):
    // a blank scale is malformed, not GPST.
    let blank_pc = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc     ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
EOF
";
    let err = Sp3::parse(blank_pc.as_bytes()).unwrap_err();
    assert!(
        matches!(err, Error::Parse(ref m) if m.contains("blank")),
        "blank %c time system must error; got {err:?}"
    );
}

#[test]
fn sp3a_with_no_pc_descriptor_is_gpst() {
    // SP3-a predates %c and is implicitly GPST; a file with no %c line still
    // parses and resolves to GPST.
    let sp3a = "\
#aP2020  6 24  0  0   .00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024  .0000000000000
+    1     1  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
*  2020  6 24  0  0   .00000000
P  1  15000.000000 -20000.000000   5000.000000    123.456789
EOF
";
    let sp3 = Sp3::parse(sp3a.as_bytes()).expect("SP3-a parses without %c");
    assert_eq!(sp3.header.version, Sp3Version::A);
    assert_eq!(sp3.header.time_system, Sp3TimeSystem::Gps);
    assert_eq!(sp3.header.time_scale, TimeScale::Gpst);
    assert!(sp3.state(id(GnssSystem::Gps, 1), 0).is_ok());
    assert!(sp3.declared_start_tick.is_some());
    assert_eq!(sp3.declared_start_tick, super::grid::product_ticks(&sp3)[0]);
}

#[test]
fn sp3a_ignores_pc_descriptor_and_stays_gpst() {
    // Even if an SP3-a file carries a %c line with a non-GPS label, SP3-a is
    // implicitly GPST and the descriptor is ignored (no error, no aliasing).
    let sp3a = "\
#aP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1     1  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c R  cc GLO ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
*  2020  6 24  0  0  0.00000000
P  1  15000.000000 -20000.000000   5000.000000    123.456789
EOF
";
    let sp3 = Sp3::parse(sp3a.as_bytes()).expect("SP3-a parses, ignoring %c");
    assert_eq!(sp3.header.time_system, Sp3TimeSystem::Gps);
    assert_eq!(sp3.header.time_scale, TimeScale::Gpst);
}

#[test]
fn abbreviated_decimal_seconds_preserve_exact_ticks() {
    assert_eq!(
        super::decimal_seconds_to_ticks(".12345678"),
        Some(12_345_678)
    );
    assert_eq!(
        super::decimal_seconds_to_ticks(".123456780"),
        Some(12_345_678)
    );
    for invalid in ["", ".", ".123456789", "-.12345678"] {
        assert_eq!(super::decimal_seconds_to_ticks(invalid), None);
    }
}

#[test]
fn valid_gps_pc_descriptor_parses() {
    // A valid GPS %c on an SP3-c file resolves to GPST (the SP3C_FILE fixture).
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    assert_eq!(sp3.header.time_system, Sp3TimeSystem::Gps);
    assert_eq!(sp3.header.time_scale, TimeScale::Gpst);
}

fn sp3_fixture_with_time_system(label: &str) -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let text = std::fs::read_to_string(path).expect("read committed SP3 fixture");
    text.replacen("%c M  cc GPS", &format!("%c M  cc {label}"), 1)
}

#[test]
fn standard_sp3_time_system_labels_parse_from_committed_fixture() {
    for (label, system, scale) in [
        ("GLO", Sp3TimeSystem::Glonass, TimeScale::Glonasst),
        ("QZS", Sp3TimeSystem::Qzss, TimeScale::Qzsst),
        ("IRN", Sp3TimeSystem::Irnss, TimeScale::Gpst),
        ("GAL", Sp3TimeSystem::Galileo, TimeScale::Gst),
        ("BDT", Sp3TimeSystem::Beidou, TimeScale::Bdt),
        ("TAI", Sp3TimeSystem::Tai, TimeScale::Tai),
        ("UTC", Sp3TimeSystem::Utc, TimeScale::Utc),
    ] {
        let text = sp3_fixture_with_time_system(label);
        let sp3 = Sp3::parse(text.as_bytes())
            .unwrap_or_else(|err| panic!("{label} SP3 fixture should parse: {err}"));
        assert_eq!(sp3.header.time_system, system, "{label} label");
        assert_eq!(sp3.header.time_scale, scale, "{label} core scale");
        assert_eq!(sp3.header.time_system.label(), label);
        assert_eq!(sp3.epoch_count(), 96);
    }
}

#[test]
fn bogus_sp3_time_system_label_errors() {
    let text = sp3_fixture_with_time_system("BAD");
    let err = Sp3::parse(text.as_bytes()).unwrap_err();
    assert!(
        matches!(err, Error::Parse(ref m) if m.contains("BAD")),
        "bogus time-system label must error; got {err:?}"
    );
}

#[test]
fn malformed_mjd_fraction_errors() {
    let bad = SP3C_FILE.replace("59024 0.0000000000000", "59024 NOT_A_NUMBER");
    assert_parse_error_contains(&bad, "mjd_fraction");
}

#[test]
fn epoch_line_rejects_invalid_civil_month() {
    let bad = SP3C_FILE.replacen(
        "*  2020  6 24  0  0  0.00000000",
        "*  2020 13 24  0  0  0.00000000",
        1,
    );
    assert_parse_error_contains(&bad, "valid civil date");
}

#[test]
fn epoch_line_rejects_invalid_civil_hour() {
    let bad = SP3C_FILE.replacen(
        "*  2020  6 24  0  0  0.00000000",
        "*  2020  6 24 24  0  0.00000000",
        1,
    );
    assert_parse_error_contains(&bad, "valid civil time");
}

#[test]
fn gps_time_system_rejects_leap_second_epoch_label() {
    let bad = SP3C_FILE.replacen(
        "*  2020  6 24  0  0  0.00000000",
        "*  2016 12 31 23 59 60.00000000",
        1,
    );
    assert_parse_error_contains(&bad, "valid civil time");
}

#[test]
fn line_one_start_is_read_under_the_time_system_pc_names() {
    // Line 1 comes before `%c`; its start is read under the file's time
    // system once `%c` names it. GPS and GLONASS time did not skip the labels
    // UTC skipped before 1961-08-01 and 1968-02-01, and GPS time has no `:60`.
    let parse = |time_system: &str, line1: &str| {
        let text = SP3C_FILE
            .replacen("%c G  cc GPS", &format!("%c G  cc {time_system}"), 1)
            .replacen("#cP2020  6 24  0  0  0.00000000", &format!("#cP{line1}"), 1);
        let sp3 = Sp3::parse(text.as_bytes()).expect("SP3");
        assert_eq!(
            sp3.declared_start_j2000_s.is_some(),
            sp3.declared_start_tick.is_some(),
            "{time_system} {line1}"
        );
        sp3.declared_start_j2000_s()
    };
    assert_eq!(
        parse("GPS", "1961  7 31 23 59 59.97000000"),
        Some(-1_212_408_000.03)
    );
    assert_eq!(
        parse("GPS", "1968  1 31 23 59 59.95000000"),
        Some(-1_007_208_000.05)
    );
    assert_eq!(parse("GPS", "1960 12 31 23 59 60.00300000"), None);
    assert_eq!(parse("GPS", "2016 12 31 23 59 60.50000000"), None);
    assert_eq!(parse("UTC", "1961  7 31 23 59 59.97000000"), None);
    assert_eq!(parse("UTC", "1968  1 31 23 59 59.95000000"), None);
    assert!(parse("UTC", "1960 12 31 23 59 60.00300000").is_some());
    assert!(parse("UTC", "2016 12 31 23 59 60.50000000").is_some());
    assert_eq!(
        parse("GLO", "1961  7 31 23 59 59.97000000"),
        Some(-1_212_408_000.03)
    );
    assert_eq!(parse("GLO", "1960 12 31 23 59 60.00300000"), None);
    assert_eq!(parse("GLO", "2016 12 31 23 59 60.50000000"), None);
    assert!(parse("GLO", "2017  1  1  2 59 60.50000000").is_some());
    assert!(parse("GLO", "1961  1  1  2 59 60.00300000").is_some());
    assert_eq!(parse("GLO", "1961  8  1  2 59 59.97000000"), None);
    // On each listed day end a GPS start runs to 60 s and takes no `:60`.
    for ((year, month, day), text, _) in crate::validate::pre_1972_day_end_labels() {
        let second: f64 = text.parse().expect("second");
        let line1 = format!("{year:4} {month:2} {day:2} 23 59 {second:11.8}");
        assert_eq!(parse("GPS", &line1).is_some(), second < 60.0, "{line1}");
    }
}

#[test]
fn utc_time_system_accepts_leap_second_epoch_label() {
    let utc = SP3C_FILE
        .replacen("%c G  cc GPS", "%c G  cc UTC", 1)
        .replacen(
            "*  2020  6 24  0  0  0.00000000",
            "*  2016 12 31 23 59 60.00000000",
            1,
        );
    let sp3 = Sp3::parse(utc.as_bytes()).expect("UTC SP3 leap-second epoch");
    assert_eq!(sp3.header.time_system, Sp3TimeSystem::Utc);
    assert_eq!(sp3.epochs[0].scale, TimeScale::Utc);
}

fn civil_boundary_product(
    scale: &str,
    before: &str,
    after: &str,
    extra: Option<(&str, usize)>,
) -> Sp3 {
    use std::fmt::Write as _;
    let header = SP3C_FILE.split("\n* ").next().unwrap();
    let mut file = header.replacen("%c G  cc GPS", &format!("%c G  cc {scale}"), 1);
    let mut record = |label: &str, offset: usize| {
        let x = 15_000.0 + offset as f64;
        let clock = 120.0 + offset as f64;
        write!(
            file,
            "\n*  {label}\nPG01{x:14.6}{:14.6}{:14.6}{clock:14.6}",
            -20_000.0, 5000.0
        )
        .unwrap();
    };
    record(before, 0);
    if let Some((label, offset)) = extra {
        record(label, offset);
    }
    for i in 0..11 {
        record(&format!("{after} {i:2}.00000000"), i + 1);
    }
    file.push_str("\nEOF\n");
    Sp3::parse_str(&file).unwrap()
}

#[test]
fn sp3_historical_leap_second_interpolates_across_an_omitted_record() {
    let product = civil_boundary_product(
        "UTC",
        "1978 12 31 23 59 59.00000000",
        "1979  1  1  0  0",
        None,
    );
    let midnight = product.epochs[1].julian_date().unwrap();
    let leap = Instant {
        scale: TimeScale::Utc,
        repr: InstantRepr::JulianDate(
            JulianDateSplit::new(midnight.jd_whole, -1.0 / 86400.0).unwrap(),
        ),
    };
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    // The civil interval is two seconds. RTKLIB's linear clock uses the
    // average of the two endpoint clocks at its midpoint.
    let expected = ((120.0_f64 * 1e-6 + 121.0 * 1e-6) * 0.5).to_bits();
    assert_eq!(
        product
            .position(sat, leap)
            .unwrap()
            .clock_s
            .unwrap()
            .to_bits(),
        expected
    );
    let cached = PreciseEphemerisInterpolant::from_sp3(&product);
    assert_eq!(
        cached
            .position(sat, leap)
            .unwrap()
            .clock_s
            .unwrap()
            .to_bits(),
        expected
    );
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    assert_eq!(
        mapped
            .position(sat, leap)
            .unwrap()
            .clock_s
            .unwrap()
            .to_bits(),
        expected
    );
}

#[test]
fn sp3_civil_queries_retain_the_split_immediately_before_midnight() {
    let product = civil_boundary_product(
        "UTC",
        "2016 12 31 23 59 59.99999999",
        "2017  1  1  0  0",
        None,
    );
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let query = product.epochs[0];
    let expected = (120.0_f64 * 1e-6).to_bits();
    assert_eq!(
        product
            .position(sat, query)
            .unwrap()
            .clock_s
            .unwrap()
            .to_bits(),
        expected
    );
    assert_eq!(
        PreciseEphemerisInterpolant::from_sp3(&product)
            .position(sat, query)
            .unwrap()
            .clock_s
            .unwrap()
            .to_bits(),
        expected
    );
}

#[test]
fn sp3_nanosecond_queries_reach_the_record_immediately_before_midnight() {
    let product = civil_boundary_product(
        "UTC",
        "2016 12 31 23 59 59.99999999",
        "2017  1  1  0  0",
        None,
    );
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let query = Instant::from_nanos(TimeScale::Utc, 536_500_799_999_999_990);
    let cached = PreciseEphemerisInterpolant::from_sp3(&product);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    let expected = (120.0_f64 * 1e-6).to_bits();
    for state in [
        product.position(sat, query),
        cached.position(sat, query),
        mapped.position(sat, query),
    ] {
        assert_eq!(state.unwrap().clock_s.unwrap().to_bits(), expected);
    }
}

#[test]
fn sp3_exact_queries_distinguish_records_in_the_same_second() {
    for scale in ["UTC", "GLO", "GPS", "GAL", "TAI", "QZS", "BDT", "IRN"] {
        let product = civil_boundary_product(
            scale,
            "2017  1  1  0  0  0.00000000",
            "2017  1  1  0  1",
            Some(("2017  1  1  0  0  0.00000001", 2)),
        );
        let grid = product.epochs_j2000_seconds();
        assert_eq!(grid[0].to_bits(), grid[1].to_bits());
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let nanos = Instant::from_nanos(product.header.time_scale, 536_500_800_000_000_010);
        let cached = PreciseEphemerisInterpolant::from_sp3(&product);
        let mapped =
            MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap())
                .unwrap();
        for query in [nanos, product.epochs[1]] {
            for state in [
                product.position(sat, query),
                cached.position(sat, query),
                mapped.position(sat, query),
            ] {
                assert_eq!(
                    state.unwrap().clock_s.unwrap().to_bits(),
                    (122.0_f64 * 1e-6).to_bits()
                );
            }
        }
    }
}

#[test]
fn sp3_ordinary_fractional_utc_epochs_keep_rtklib_timeadd_bits() {
    let product = civil_boundary_product(
        "UTC",
        "2017  1  1  0  0  0.10000000",
        "2017  1  1  0  1",
        None,
    );
    let epochs = product.product_epochs().unwrap();
    // The fractional part from RTKLIB demo5 75a2e562 timeadd at GPS−UTC = 18 s.
    assert_eq!(epochs[0].0.parts().1.to_bits(), 0x3fb9_9999_9999_9a00);
}

#[test]
fn sp3_utc_interpolates_across_the_start_of_the_integer_leap_table() {
    let product = civil_boundary_product(
        "UTC",
        "1971 12 31 23 59 59.00000000",
        "1972  1  1  0  0",
        None,
    );
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let midnight = product.epochs[1].julian_date().unwrap().jd_whole;
    let query = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit::new(midnight, -0.95 / 86_400.0).unwrap(),
    );
    let cached = PreciseEphemerisInterpolant::from_sp3(&product);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    // UTC extended the final minute by about 0.108 s on this date.
    // The 60.05 label falls strictly between the record clocks.
    for state in [
        product.position(sat, query),
        cached.position(sat, query),
        mapped.position(sat, query),
    ] {
        let clock = state.unwrap().clock_s.unwrap();
        assert!(clock > 120.0 * 1e-6 && clock < 121.0 * 1e-6, "{clock}");
    }
}

#[test]
fn sp3_rejects_nonexistent_historical_civil_labels() {
    for (scale, before, after, boundary_shift_s, residual_s) in [
        (
            "UTC",
            "1971 12 31 23 59 59.00000000",
            "1972  1  1  0  0",
            0.0,
            -0.5,
        ),
        (
            "GLO",
            "1972  1  1  2 59 59.00000000",
            "1972  1  1  3  0",
            10_800.0,
            -0.5,
        ),
        (
            "UTC",
            "1961  7 31 23 59 59.00000000",
            "1961  8  1  0  0",
            0.0,
            -0.03,
        ),
        (
            "GLO",
            "1961  8  1  2 59 59.00000000",
            "1961  8  1  3  0",
            10_800.0,
            -0.03,
        ),
    ] {
        let product = civil_boundary_product(scale, before, after, None);
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let midnight = product.epochs[1].julian_date().unwrap().jd_whole;
        let boundary = midnight + boundary_shift_s / 86_400.0;
        let query = Instant::from_julian_date(
            product.header.time_scale,
            JulianDateSplit::new(boundary, residual_s / 86_400.0).unwrap(),
        );
        let cached = PreciseEphemerisInterpolant::from_sp3(&product);
        let mapped =
            MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap())
                .unwrap();
        for state in [
            product.position(sat, query),
            cached.position(sat, query),
            mapped.position(sat, query),
        ] {
            assert!(matches!(state, Err(Error::InvalidInput(_))), "{state:?}");
        }
    }
}

#[test]
fn sp3_scalar_and_exact_queries_reject_a_skipped_utc_second() {
    use crate::astro::time::ExactEpoch;
    for (scale, before, after) in [
        ("UTC", "1961  7 31 23 59 59.00000000", "1961  8  1  0  0"),
        ("GLO", "1961  8  1  2 59 59.00000000", "1961  8  1  3  0"),
    ] {
        let product = civil_boundary_product(scale, before, after, None);
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let query = product.epoch_j2000_s[0] + 0.97;
        let exact = ExactEpoch::from_j2000_seconds(query).unwrap().query();
        let cached = PreciseEphemerisInterpolant::from_sp3(&product);
        let mapped =
            MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap())
                .unwrap();
        for state in [
            product.position_at_j2000_seconds(sat, query),
            cached.position_at_j2000_seconds(sat, query),
            mapped.position_at_j2000_seconds(sat, query),
            product.position_at_epoch_query(sat, &exact),
            cached.position_at_epoch_query(sat, &exact),
            mapped.position_at_epoch_query(sat, &exact),
        ] {
            assert!(
                matches!(state, Err(Error::InvalidInput(_))),
                "{scale}: {state:?}"
            );
        }
    }
}

#[test]
fn sp3_glonass_midnight_has_no_leap_interval() {
    let product = civil_boundary_product(
        "GLO",
        "2016 12 31 23 59 59.00000000",
        "2017  1  1  0  0",
        None,
    );
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let query = product.epoch_j2000_s[0] + 0.5;
    let expected = ((120.0_f64 * 1e-6 + 121.0 * 1e-6) * 0.5).to_bits();
    let cached = PreciseEphemerisInterpolant::from_sp3(&product);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    for state in [
        product.position_at_j2000_seconds(sat, query),
        cached.position_at_j2000_seconds(sat, query),
        mapped.position_at_j2000_seconds(sat, query),
    ] {
        assert_eq!(state.unwrap().clock_s.unwrap().to_bits(), expected);
    }
}

#[test]
fn sp3_glonass_leap_labels_keep_their_order_at_three_am() {
    let product = civil_boundary_product(
        "GLO",
        "2017  1  1  2 59 59.00000000",
        "2017  1  1  3  0",
        Some(("2017  1  1  2 59 60.25000000", 0)),
    );
    let text = product.to_sp3_string().unwrap();
    assert!(text.contains("*  2017  1  1  2 59 60.25000000"));
    assert_eq!(
        super::write::record_epoch_tt(product.epochs[1], Sp3TimeSystem::Glonass, 0.0).unwrap(),
        crate::astro::frames::iers2010::date::Offset::tt_from_utc_day(57_753, 86_400_250_000_000)
            .unwrap(),
    );
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let cached = PreciseEphemerisInterpolant::from_sp3(&product);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    for (index, clock) in [(1, 120.0_f64), (2, 121.0_f64)] {
        let query = product.epochs[index];
        for state in [
            product.position(sat, query),
            cached.position(sat, query),
            mapped.position(sat, query),
        ] {
            assert_eq!(
                state.unwrap().clock_s.unwrap().to_bits(),
                (clock * 1e-6).to_bits()
            );
        }
    }
}

#[test]
fn sp3_scoring_reads_the_glonass_leap_record() {
    use crate::orbit_scoring::{OrbitSource, PredictedSp3};
    let product = civil_boundary_product(
        "GLO",
        "2017  1  1  2 59 59.00000000",
        "2017  1  1  3  0",
        Some(("2017  1  1  2 59 60.25000000", 20)),
    );
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let source = PredictedSp3::with_cutoff(&product, product.epochs[0]).unwrap();
    let state = source
        .state_at_record_instant(sat, product.epochs[1], 536_511_600.25)
        .unwrap();
    assert_eq!(
        state.clock_s.unwrap().to_bits(),
        (140.0_f64 * 1e-6).to_bits()
    );
    assert_eq!(
        state.position_ecef_m[0].to_bits(),
        15_020_000.0_f64.to_bits()
    );
}

#[test]
fn sp3_earth_fixed_scoring_crosses_the_glonass_leap() {
    use crate::orbit_scoring::{
        score_orbit, ClockDatum, OrbitScoreOptions, PredictedSp3, SisreWeightSelection,
        SisreWeights, TriadVelocity,
    };
    let product = civil_boundary_product(
        "GLO",
        "2017  1  1  2 59 59.00000000",
        "2017  1  1  3  0",
        Some(("2017  1  1  2 59 60.25000000", 20)),
    );
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let source = PredictedSp3::with_cutoff(&product, product.epochs[0]).unwrap();
    let mut options = OrbitScoreOptions::new(vec![0.0, 1.5, 20.0]);
    options.triad = TriadVelocity::EarthFixed;
    options.clock_datum = ClockDatum::Unadjusted;
    options.sisre_weights = SisreWeightSelection::Fixed(SisreWeights::new(1.0, 1.0).unwrap());
    let score = score_orbit(&source, &product, &[sat], &options).unwrap();
    let leap_bin = &score.per_satellite[0].bins[0];
    assert_eq!(score.coverage.scored, product.epoch_count() - 1);
    assert_eq!(leap_bin.count, 1);
    assert_eq!(leap_bin.clock.unwrap().max_abs_m.to_bits(), 0);
}

#[test]
fn sp3_civil_scalar_grids_stay_ascending_at_fractional_leap_labels() {
    for (scale, before, after, leap) in [
        (
            "UTC",
            "2016 12 31 23 59 59.00000000",
            "2017  1  1  0  0",
            "2016 12 31 23 59 60.25000000",
        ),
        (
            "GLO",
            "2017  1  1  2 59 59.00000000",
            "2017  1  1  3  0",
            "2017  1  1  2 59 60.25000000",
        ),
    ] {
        let product = civil_boundary_product(scale, before, after, Some((leap, 0)));
        let grid = product.epoch_grid_seconds();
        assert_eq!(grid.len(), product.epoch_count());
        assert!(grid.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(grid[1].to_bits(), grid[2].to_bits());
        assert_eq!(grid[2].to_bits(), (grid[0] + 1.0).to_bits());
    }
}

#[test]
fn sp3_civil_grid_preserves_distinct_nodes_through_reconstruction_and_storage() {
    for (scale, before, after, leap) in [
        (
            "UTC",
            "2016 12 31 23 59 59.12345678",
            "2017  1  1  0  0",
            "2016 12 31 23 59 60.25000000",
        ),
        (
            "GLO",
            "2017  1  1  2 59 59.12345678",
            "2017  1  1  3  0",
            "2017  1  1  2 59 60.25000000",
        ),
    ] {
        let product = civil_boundary_product(scale, before, after, Some((leap, 20)));
        let cached = PreciseEphemerisInterpolant::from_sp3(&product);
        let rebuilt =
            PreciseEphemerisInterpolant::from_sp3_samples(product.precise_ephemeris_samples())
                .unwrap();
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let direct =
            PreciseEphemerisSamples::from_samples(product.precise_ephemeris_samples()).unwrap();
        let grid = product.epoch_grid_seconds();
        let node = product.position(sat, product.epochs[0]).unwrap();
        assert_eq!(
            direct.position_at_j2000_seconds(sat, grid[0]).unwrap(),
            node
        );
        let midnight = product.position(sat, product.epochs[2]).unwrap();
        assert_eq!(grid[1].to_bits(), grid[2].to_bits());
        assert_eq!(
            product.position_at_j2000_seconds(sat, grid[0]).unwrap(),
            node
        );
        for handle in [cached, rebuilt] {
            let reopened =
                MmapPreciseEphemerisInterpolant::from_vec(handle.to_mmap_store_bytes().unwrap())
                    .unwrap();
            for (q, expected) in [(grid[0], node), (grid[1], midnight)] {
                for state in [
                    handle.position_at_j2000_seconds(sat, q).unwrap(),
                    reopened.position_at_j2000_seconds(sat, q).unwrap(),
                ] {
                    assert_eq!(
                        state.position.as_array().map(f64::to_bits),
                        expected.position.as_array().map(f64::to_bits)
                    );
                    assert_eq!(
                        state.clock_s.map(f64::to_bits),
                        expected.clock_s.map(f64::to_bits)
                    );
                }
            }
            let leap = product.epochs[1];
            let expected = product
                .position(sat, leap)
                .unwrap()
                .clock_s
                .map(f64::to_bits);
            assert_ne!(expected, midnight.clock_s.map(f64::to_bits));
            assert_eq!(
                handle
                    .position(sat, leap)
                    .unwrap()
                    .clock_s
                    .map(f64::to_bits),
                expected
            );
            assert_eq!(
                reopened
                    .position(sat, leap)
                    .unwrap()
                    .clock_s
                    .map(f64::to_bits),
                expected
            );
        }
    }
}

fn utc_subsecond_product(fractional_second: &str, empty_epoch: bool, first_codes: [i16; 4]) -> Sp3 {
    use std::fmt::Write as _;

    let header = SP3C_FILE.split("\n* ").next().unwrap();
    let mut text = header.replacen("%c G  cc GPS", "%c G  cc UTC", 1);
    let record = |text: &mut String, label: &str, [x, y, z, clock]: [i16; 4], event| {
        let codes = format!("{x:>2} {y:>2} {z:>2} {clock:>3}");
        let marker = if event { 'E' } else { ' ' };
        write!(
            text,
            "\n*  {label}\nPG01{:14.6}{:14.6}{:14.6}{:14.6} {codes} {marker}",
            15_000.0, -20_000.0, 5000.0, 120.0
        )
        .unwrap();
    };
    record(
        &mut text,
        "2020  1  1 11 59 59.00000000",
        first_codes,
        false,
    );
    if empty_epoch {
        text.push_str("\n*  2020  1  1 12  0  0.00000000");
    }
    record(
        &mut text,
        &format!("2020  1  1 12  0  {fractional_second}"),
        [20, 1, 1, 1],
        empty_epoch,
    );
    for second in 1..=10 {
        record(
            &mut text,
            &format!("2020  1  1 12  0 {second:2}.00000000"),
            [20, 1, 1, 1],
            false,
        );
    }
    text.push_str("\nEOF\n");
    Sp3::parse_str(&text).unwrap()
}

#[test]
fn sp3_empty_civil_epoch_preserves_an_ambiguous_clock_gap_in_storage() {
    let product = utc_subsecond_product("0.00000001", true, [1; 4]);
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let grid = product.epochs_j2000_seconds();
    let query = grid[1];
    assert_eq!(query.to_bits(), grid[2].to_bits());
    assert!(product
        .position(sat, product.epochs[2])
        .unwrap()
        .clock_s
        .is_some());
    let expected = product.position_at_j2000_seconds(sat, query).unwrap();
    assert_eq!(expected.clock_s, None);

    let cached = PreciseEphemerisInterpolant::from_sp3(&product);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    assert_eq!(
        cached.position_at_j2000_seconds(sat, query).unwrap(),
        expected
    );
    assert_eq!(
        mapped.position_at_j2000_seconds(sat, query).unwrap(),
        expected
    );
}

#[test]
fn scalar_sp3_variance_uses_the_same_civil_node_as_the_state() {
    use crate::astro::time::ExactEpoch;
    use crate::positioning::EphemerisSource;

    let product = utc_subsecond_product("0.00000010", false, [1; 4]);
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let query = product.epochs_j2000_seconds()[1];
    let exact = ExactEpoch::new(631_152_000, 100_000_000_000)
        .unwrap()
        .query();
    let binary = ExactEpoch::from_binary_j2000_seconds(query).unwrap();
    let expected = product.ephemeris_variance_at_epoch_query(sat, &exact, &exact);
    assert_ne!(
        expected.to_bits(),
        product
            .ephemeris_variance_at_epoch_query(sat, &binary, &binary)
            .to_bits(),
    );
    assert_eq!(
        product.position_at_j2000_seconds(sat, query).unwrap(),
        product.position(sat, product.epochs[1]).unwrap(),
    );
    let cached = PreciseEphemerisInterpolant::from_sp3(&product);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    for source in [&product as &dyn EphemerisSource, &cached, &mapped] {
        assert_eq!(
            source.ephemeris_variance_m2(sat, query, query).to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn precise_samples_preserve_positions_beyond_sp3_text_range() {
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let position = [1.0e9_f64, 2.0e7, 3.0e7];
    let samples = (0..11).map(|i| {
        PreciseEphemerisSample::new(
            sat,
            Instant::from_nanos(TimeScale::Gpst, i * 10_000_000_000),
            position,
            None,
        )
    });
    let source = PreciseEphemerisSamples::from_samples(samples).unwrap();
    let cached = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&source);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    for state in [
        source.position_at_j2000_seconds(sat, 0.0),
        mapped.position_at_j2000_seconds(sat, 0.0),
    ] {
        assert_eq!(
            state.unwrap().position.as_array().map(f64::to_bits),
            position.map(f64::to_bits),
        );
    }
}

#[test]
fn precise_samples_preserve_finite_positions_after_neville_overflow() {
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let position = [15_000_000.0, -20_000_000.0, 1.0e308_f64];
    let samples = (0..11).map(|i| {
        PreciseEphemerisSample::new(
            sat,
            Instant::from_nanos(TimeScale::Gpst, i * 10_000_000_000),
            position,
            None,
        )
    });
    let source = PreciseEphemerisSamples::from_samples(samples).unwrap();
    let cached = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&source);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    for (node, midpoint) in [
        (
            source.position_at_j2000_seconds(sat, 0.0),
            source.position_at_j2000_seconds(sat, 5.0),
        ),
        (
            cached.position_at_j2000_seconds(sat, 0.0),
            cached.position_at_j2000_seconds(sat, 5.0),
        ),
        (
            mapped.position_at_j2000_seconds(sat, 0.0),
            mapped.position_at_j2000_seconds(sat, 5.0),
        ),
    ] {
        // At a node the interpolating polynomial takes the node value.
        assert_eq!(
            node.unwrap().position.as_array().map(f64::to_bits),
            position.map(f64::to_bits),
        );
        // Earth rotation leaves Z unchanged. Its interpolant is constant.
        assert_eq!(
            midpoint.unwrap().position.as_array()[2].to_bits(),
            position[2].to_bits(),
        );
    }
}

#[test]
fn extracted_sp3_samples_keep_complete_orbits_alongside_single_records() {
    use std::fmt::Write as _;

    let header = SP3C_FILE.split("\n* ").next().unwrap();
    let mut text = header.replacen("       2 ORBIT", "      11 ORBIT", 1);
    for second in (0..=100).step_by(10) {
        writeln!(
            text,
            "\n*  2020  6 24  0 {:2} {:2}.00000000\nPG01  15000.000000 -20000.000000   5000.000000    123.456789",
            second / 60,
            second % 60,
        )
        .unwrap();
        if second == 50 {
            text.push_str("PG02  -1234.567890   2345.678901  -3456.789012    100.000000\n");
        }
    }
    text.push_str("EOF\n");
    let product = Sp3::parse_str(&text).unwrap();
    let samples = product.precise_ephemeris_samples();
    let complete = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let sparse = GnssSatelliteId::new(GnssSystem::Gps, 2).unwrap();
    assert_eq!(
        samples.iter().filter(|sample| sample.sat == sparse).count(),
        1
    );
    let epochs = product.epochs_j2000_seconds();
    let query = epochs[0] + 45.0;
    let expected = product.position_at_j2000_seconds(complete, query).unwrap();
    let source = PreciseEphemerisSamples::from_samples(samples.clone()).unwrap();
    let cached = PreciseEphemerisInterpolant::from_samples_with_accuracy(
        samples,
        product.precise_ephemeris_accuracy_samples(),
    )
    .unwrap();
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    for state in [
        source.position_at_j2000_seconds(complete, query),
        cached.position_at_j2000_seconds(complete, query),
        mapped.position_at_j2000_seconds(complete, query),
    ] {
        assert_eq!(state.unwrap(), expected);
    }
    assert!(source.position_at_j2000_seconds(sparse, epochs[5]).is_err());
}

#[test]
fn precise_sample_extraction_omits_text_position_sentinels() {
    let product =
        Sp3::parse_str(&SP3C_FILE.replacen("  15000.000000", " 999999.999999", 1)).unwrap();
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    assert!(product.state(sat, 0).is_ok());
    let epoch = product.epochs[0];
    assert!(product
        .precise_ephemeris_samples()
        .iter()
        .all(|sample| (sample.sat, sample.epoch) != (sat, epoch)));
    assert!(product
        .precise_ephemeris_accuracy_samples()
        .iter()
        .all(|sample| (sample.sat, sample.epoch) != (sat, epoch)));
}

#[test]
fn extracted_sp3_accuracy_retains_typed_format_outcomes() {
    let product = utc_subsecond_product("0.00000010", false, [99, 1, 0, 999]);
    let first = product.precise_ephemeris_accuracy_samples()[0];
    assert_eq!(first.position_variance_m2[0], Sp3AccuracyValue::TooLarge);
    assert_eq!(
        first.position_variance_m2[2],
        Sp3AccuracyValue::Known(1.0e-6)
    );
    assert_eq!(first.clock_variance_m2, Sp3AccuracyValue::TooLarge);

    let text = SP3C_FILE.replacen("1.2500000", "0.0000000", 1).replacen(
        "123.456789\n",
        "123.456789  1\n",
        1,
    );
    let product = Sp3::parse_str(&text).unwrap();
    let first = product.precise_ephemeris_accuracy_samples()[0];
    assert_eq!(first.position_variance_m2[0], Sp3AccuracyValue::InvalidBase);
    assert_eq!(first.position_variance_m2[1], Sp3AccuracyValue::Unknown);
}

#[test]
fn extracted_sp3_accuracy_preserves_zero_exponents_and_variance() {
    use crate::positioning::EphemerisSource;

    let product = utc_subsecond_product("0.00000010", false, [0; 4]);
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let cached = PreciseEphemerisInterpolant::from_samples_with_accuracy(
        product.precise_ephemeris_samples(),
        product.precise_ephemeris_positioning_accuracy_samples(),
    )
    .unwrap();
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    let epochs = product.epochs_j2000_seconds();
    let expected = |query| product.ephemeris_variance_m2(sat, query, query).to_bits();
    // RTKLIB readsp3b assigns zero deviations to nonpositive exponents.
    assert_eq!(expected(epochs[0]), 0.0_f64.to_bits());
    assert_ne!(expected(epochs[2]), 0.0_f64.to_bits());
    for query in epochs {
        for source in [&cached as &dyn EphemerisSource, &mapped] {
            assert_eq!(
                source.ephemeris_variance_m2(sat, query, query).to_bits(),
                expected(query),
            );
        }
    }
}

#[test]
fn sp3_samples_interpolate_finite_clocks_after_weighted_numerator_overflow() {
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let clock = 1e308_f64;
    let samples = (0..12).map(|i| {
        PreciseEphemerisSample::new(
            sat,
            Instant::from_nanos(TimeScale::Gpst, i * 10_000_000_000),
            [15_000_000.0, -20_000_000.0, 5_000_000.0],
            Some(clock),
        )
    });
    let cached = PreciseEphemerisInterpolant::from_sp3_samples(samples).unwrap();
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    // The exact linear interpolant of a constant is that constant.
    for state in [
        cached.position_at_j2000_seconds(sat, 5.0),
        mapped.position_at_j2000_seconds(sat, 5.0),
    ] {
        assert_eq!(
            state.unwrap().clock_s.map(f64::to_bits),
            Some(clock.to_bits())
        );
    }
}

#[test]
fn sp3_glonass_leap_changes_the_nearest_clock_for_variance() {
    let product = civil_boundary_product(
        "GLO",
        "2017  1  1  2 59 59.00000000",
        "2017  1  1  3  0",
        None,
    );
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let query = crate::astro::time::ExactEpoch::from_j2000_seconds(536_511_599.75)
        .unwrap()
        .query();
    let cached = PreciseEphemerisInterpolant::from_sp3(&product);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(cached.to_mmap_store_bytes().unwrap()).unwrap();
    // With blank accuracy codes, the RTKLIB clock standard deviation is
    // EXTERR_CLK times 0.75 s, the distance to 02:59:59 through the leap.
    #[allow(clippy::disallowed_methods)] // literal exponent
    let expected = (1.0e-3_f64 * 0.75).powi(2).to_bits();
    for variance in [
        product.accuracy_variance_at_epoch_query(sat, &query),
        cached.accuracy_variance_at_epoch_query(sat, &query),
        mapped.accuracy_variance_at_epoch_query(sat, &query),
    ] {
        assert_eq!(variance.to_bits(), expected);
    }
}

#[test]
fn utc_time_system_accepts_fractional_leap_second_epoch_label() {
    let utc = SP3C_FILE
        .replacen("%c G  cc GPS", "%c G  cc UTC", 1)
        .replacen(
            "*  2020  6 24  0  0  0.00000000",
            "*  2016 12 31 23 59 60.50000000",
            1,
        );

    let sp3 = Sp3::parse(utc.as_bytes()).expect("UTC SP3 fractional leap-second epoch");
    let split = sp3.epochs[0]
        .julian_date()
        .expect("SP3 epoch stored as split JD");

    assert_eq!(sp3.header.time_system, Sp3TimeSystem::Utc);
    assert_eq!(sp3.epochs[0].scale, TimeScale::Utc);
    // Held as the RINEX clock reader holds a leap-second label: on the next
    // day's boundary less the half second remaining to it.
    assert_eq!(split.jd_whole, 2_457_754.5);
    assert_eq!(split.fraction, -0.5 / crate::constants::SECONDS_PER_DAY);
}

/// A leap-second label and the next day's same-second label are two epochs.
/// Carried past the day boundary on its own day's grid, 23:59:60.67959836
/// rounded onto the split of 00:00:00.67959836 (both `0x3ee07ee091200000`);
/// held on the next day's boundary less the 0.32040164 s remaining, it is a
/// different split, and the writer restates each line.
#[test]
fn utc_leap_second_label_is_distinct_from_the_next_days_label() {
    let utc = SP3C_FILE
        .replacen("%c G  cc GPS", "%c G  cc UTC", 1)
        .replacen(
            "*  2020  6 24  0  0  0.00000000",
            "*  2016 12 31 23 59 60.67959836",
            1,
        )
        .replacen(
            "*  2020  6 24  0 15  0.00000000",
            "*  2017  1  1  0  0  0.67959836",
            1,
        );
    let sp3 = Sp3::parse(utc.as_bytes()).expect("UTC SP3 with a leap-second label");
    let leap = sp3.epochs[0].julian_date().unwrap();
    let next = sp3.epochs[1].julian_date().unwrap();
    assert_eq!((leap.jd_whole, next.jd_whole), (2_457_754.5, 2_457_754.5));
    assert_eq!(leap.fraction.to_bits(), 0xbecf_1ba0_3eb9_44a4);
    assert_eq!(next.fraction.to_bits(), 0x3ee0_7ee0_9120_0000);

    let text = sp3.to_sp3_string().expect("both epochs write");
    assert!(text.contains("*  2016 12 31 23 59 60.67959836\n"), "{text}");
    assert!(text.contains("*  2017  1  1  0  0  0.67959836\n"), "{text}");
    let reparsed = Sp3::parse(text.as_bytes()).expect("the written product reparses");
    assert_eq!(reparsed.epochs, sp3.epochs);
}

#[test]
fn utc_time_system_rejects_malformed_leap_second_epoch_without_panic() {
    let bad = SP3C_FILE
        .replacen("%c G  cc GPS", "%c G  cc UTC", 1)
        .replacen(
            "*  2020  6 24  0  0  0.00000000",
            "*  2016 12 31 23 59 61.00000000",
            1,
        );

    assert_parse_error_contains(&bad, "valid civil time");
}

#[test]
fn truncated_position_record_errors() {
    let bad = SP3C_FILE.replace(
        "PG01  15000.000000 -20000.000000   5000.000000    123.456789",
        "PG01  15000.000000 -20000.000000",
    );
    assert_parse_error_contains(&bad, "position record truncated");
}

#[test]
fn truncated_velocity_record_errors() {
    let bad = SP3D_FILE.replace(
        "VG05  10000.000000 -20000.000000  30000.000000      1.000000",
        "VG05  10000.000000 -20000.000000",
    );
    assert_parse_error_contains(&bad, "velocity record truncated");
}

#[test]
fn non_finite_position_coordinate_errors() {
    let bad_line = format!(
        "PG01{:>14}{:>14}{:>14}{:>14}",
        "NaN", "-20000.000000", "5000.000000", "123.456789"
    );
    let bad = SP3C_FILE.replace(
        "PG01  15000.000000 -20000.000000   5000.000000    123.456789",
        &bad_line,
    );
    assert_parse_error_contains(&bad, "coordinate is not a finite number");
}

#[test]
fn non_finite_clock_errors() {
    let bad_line = format!(
        "PG01{:>14}{:>14}{:>14}{:>14}",
        "15000.000000", "-20000.000000", "5000.000000", "NaN"
    );
    let bad = SP3C_FILE.replace(
        "PG01  15000.000000 -20000.000000   5000.000000    123.456789",
        &bad_line,
    );
    assert_parse_error_contains(&bad, "clock is not a finite number");
}

#[test]
fn non_finite_velocity_coordinate_errors() {
    let bad_line = format!(
        "VG05{:>14}{:>14}{:>14}{:>14}",
        "NaN", "-20000.000000", "30000.000000", "1.000000"
    );
    let bad = SP3D_FILE.replace(
        "VG05  10000.000000 -20000.000000  30000.000000      1.000000",
        &bad_line,
    );
    assert_parse_error_contains(&bad, "coordinate is not a finite number");
}

#[test]
fn non_finite_clock_rate_errors() {
    let bad_line = format!(
        "VG05{:>14}{:>14}{:>14}{:>14}",
        "10000.000000", "-20000.000000", "30000.000000", "NaN"
    );
    let bad = SP3D_FILE.replace(
        "VG05  10000.000000 -20000.000000  30000.000000      1.000000",
        &bad_line,
    );
    assert_parse_error_contains(&bad, "clock is not a finite number");
}

#[test]
fn velocity_only_record_produces_no_state() {
    // A V-record with no preceding P-record for that sat at the epoch must NOT
    // synthesize a (0,0,0) geocenter position. The satellite is left absent.
    let vel_only = "\
#dV2022  1  2  3  4  5.00000000       1 ORBIT IGS20 FIT  TST
## 2191 270245.00000000   300.00000000 59581 0.1281597222222
+    1   G05  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
*  2022  1  2  3  4  5.00000000
VG05  10000.000000 -20000.000000  30000.000000      1.000000
EOF
";
    let sp3 = Sp3::parse(vel_only.as_bytes()).expect("parse velocity-only");
    // No state for G05: a fabricated (0,0,0) must never be exposed.
    let err = sp3.state(id(GnssSystem::Gps, 5), 0).unwrap_err();
    assert_eq!(err, Error::UnknownSatellite(id(GnssSystem::Gps, 5)));
    // states_at must likewise be empty for this epoch.
    assert!(
        sp3.states_at(0).unwrap().is_empty(),
        "no (0,0,0) state leaked"
    );
    // The velocity the record carried is held nowhere, so it is counted.
    assert_eq!(sp3.skipped_records, 1);
}

#[test]
fn position_then_velocity_augments_velocity() {
    // The normal P-then-V case still augments the existing position state with
    // the velocity (regression guard for the #4 fix).
    let sp3 = Sp3::parse(SP3D_FILE.as_bytes()).unwrap();
    let st = sp3.state(id(GnssSystem::Gps, 5), 0).unwrap();
    // Real position (not the fabricated geocenter).
    assert_eq!(st.position.x_m, 10000.0 * 1_000.0);
    let v = st
        .velocity
        .expect("velocity augmented onto the P-record state");
    assert_eq!(v.vx_m_s, 10000.0 * 0.1);
    assert_eq!(v.vy_m_s, -20000.0 * 0.1);
    assert_eq!(v.vz_m_s, 30000.0 * 0.1);
}

#[test]
fn position_record_before_epoch_errors() {
    let bad = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
PG01  15000.000000 -20000.000000   5000.000000    123.456789
EOF
";
    let err = Sp3::parse(bad.as_bytes()).unwrap_err();
    assert!(
        matches!(err, Error::Parse(ref m) if m.contains("before any epoch")),
        "got {err:?}"
    );
}

#[test]
fn non_utf8_input_errors() {
    let bytes = [0xffu8, 0xfe, 0x00, 0x01];
    let err = Sp3::parse(&bytes).unwrap_err();
    assert!(
        matches!(err, Error::Parse(ref m) if m.contains("UTF-8")),
        "got {err:?}"
    );
}

#[test]
fn multibyte_comment_text_errors_without_panicking() {
    let err = Sp3::parse(b"/*\xc3\xa9\n").unwrap_err();
    assert!(
        matches!(err, Error::Parse(ref m) if m.contains("ASCII")),
        "got {err:?}"
    );
}

#[test]
fn trailing_truncation_after_eof_tolerated() {
    // Lines after EOF are ignored; parse still succeeds with the prior epochs.
    let truncated = format!("{SP3C_FILE}garbage line that should be ignored\n");
    let sp3 = Sp3::parse(truncated.as_bytes()).unwrap();
    assert_eq!(sp3.epoch_count(), 2);
}

// --- Property-style tests (round-trip on the value contracts) ------------

#[test]
fn sv_token_round_trips_through_display() {
    // Valid system+PRN pairs parse back to the same id, which is the parser's
    // identity contract for the satellite list.
    for (sys, prns) in [
        (GnssSystem::Gps, &[1u8, 5, 9, 12, 30, 32][..]),
        (GnssSystem::Glonass, &[1u8, 5, 9, 12, 26, 27][..]),
        (GnssSystem::Galileo, &[1u8, 5, 9, 12, 30, 36][..]),
        (GnssSystem::BeiDou, &[1u8, 5, 9, 12, 30, 63][..]),
        (GnssSystem::Qzss, &[1u8, 5, 9][..]),
        (GnssSystem::Navic, &[1u8, 5, 9, 14][..]),
        (GnssSystem::Sbas, &[20u8, 23, 36, 58][..]),
    ] {
        for &prn in prns {
            let want = id(sys, prn);
            let token = want.to_string(); // e.g. "G01"
            let got = super::parse_sv_token(&token, Some(Sp3Version::D))
                .unwrap_or_else(|| panic!("token {token:?} failed to parse"));
            assert_eq!(got, want);
        }
    }
}

#[test]
fn sp3a_bare_numeric_prn_is_gps() {
    // SP3-a omits the constellation letter: a bare PRN is GPS.
    assert_eq!(
        super::parse_sv_token(" 7", Some(Sp3Version::A)),
        Some(id(GnssSystem::Gps, 7))
    );
    assert_eq!(
        super::parse_sv_token("23", Some(Sp3Version::A)),
        Some(id(GnssSystem::Gps, 23))
    );
}

#[test]
fn multibyte_line_does_not_panic() {
    // SP3 is ASCII, but a stray multibyte char must not panic the fixed-column
    // slicer (it should surface as a parse error, not an abort).
    let file = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789 \u{00e9}\u{00e9}\u{00e9}
EOF
";
    // Must not panic; either parses (ignoring the trailing garbage) or errors.
    let _ = Sp3::parse(file.as_bytes());
}

#[test]
fn coordinate_sign_and_magnitude_preserved() {
    // A small fuzz over signed magnitudes parsed through fixed columns: build a
    // position record for each, parse, and require the meters back equals
    // km*1000 exactly (no rounding in the unit step).
    for &km in &[0.000001f64, -12345.678901, 26560.123456, -26560.999999] {
        // Position record columns: P(0) sv(1..4) x(4..18) y(18..32) z(32..46)
        // clk(46..60). Each numeric field is exactly 14 wide.
        let line = format!("PG01{:14.6}{:14.6}{:14.6}{:14.6}", km, km, km, 0.0);
        let file = format!(
            "#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST\n\
## 2111 432000.00000000   900.00000000 59024 0.0000000000000\n\
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
*  2020  6 24  0  0  0.00000000\n\
{line}\n\
EOF\n"
        );
        let sp3 = Sp3::parse(file.as_bytes()).unwrap();
        let st = sp3.state(id(GnssSystem::Gps, 1), 0).unwrap();
        assert_eq!(st.position.x_m, km * 1_000.0, "km={km}");
        assert_eq!(st.position.z_m, km * 1_000.0, "km={km}");
    }
}

// --- writer round-trip ------------------------------------------------------

/// Re-parse the written SP3 and assert it is semantically equal to `original`:
/// same epochs, satellite set, positions (mm), clocks (sub-ns), velocities.
fn assert_round_trip(original: &Sp3) {
    let text = original.to_sp3_string().expect("serialize SP3 product");
    let reparsed = Sp3::parse(text.as_bytes())
        .unwrap_or_else(|e| panic!("re-parse of written SP3 failed: {e}\n--- written ---\n{text}"));

    // Header derived from the product, not hardcoded.
    assert_eq!(reparsed.header.version, original.header.version, "version");
    assert_eq!(
        reparsed.header.time_scale, original.header.time_scale,
        "time scale"
    );
    assert_eq!(
        reparsed.header.time_system, original.header.time_system,
        "time system"
    );
    assert_eq!(
        reparsed.header.coordinate_system, original.header.coordinate_system,
        "coordinate system"
    );
    assert_eq!(
        reparsed.header.data_used, original.header.data_used,
        "data used"
    );
    assert_eq!(
        reparsed.header.file_type, original.header.file_type,
        "file type"
    );
    assert_eq!(
        reparsed.header.pos_vel_base, original.header.pos_vel_base,
        "pos/vel base"
    );
    assert_eq!(
        reparsed.header.clock_rate_base, original.header.clock_rate_base,
        "clock/rate base"
    );
    assert_eq!(
        reparsed.header.satellites, original.header.satellites,
        "satellite list"
    );
    assert_eq!(
        reparsed.header.satellite_accuracy_codes, original.header.satellite_accuracy_codes,
        "satellite accuracy codes"
    );
    assert_eq!(
        reparsed.header.num_epochs, original.header.num_epochs,
        "header epoch count"
    );
    assert_eq!(reparsed.comments, original.comments, "comments");
    assert_eq!(reparsed.epochs.len(), original.epochs.len(), "epoch count");

    for i in 0..original.epochs.len() {
        let ja = original.epochs[i].julian_date().unwrap();
        let jb = reparsed.epochs[i].julian_date().unwrap();
        assert!(
            ((ja.jd_whole + ja.fraction) - (jb.jd_whole + jb.fraction)).abs() < 1.0e-9,
            "epoch {i} time differs"
        );

        let sa = original.states_at(i).unwrap();
        let sb = reparsed.states_at(i).unwrap();
        let ka: Vec<_> = sa.keys().copied().collect();
        let kb: Vec<_> = sb.keys().copied().collect();
        assert_eq!(ka, kb, "satellite set at epoch {i}");

        for (sat, a) in sa {
            let b = &sb[sat];
            let (pa, pb) = (a.position.as_array(), b.position.as_array());
            for k in 0..3 {
                assert!(
                    (pa[k] - pb[k]).abs() < 1.0e-3,
                    "epoch {i} {sat:?} pos[{k}] {} vs {}",
                    pa[k],
                    pb[k]
                );
            }
            match (a.clock_s, b.clock_s) {
                (Some(x), Some(y)) => {
                    assert!(
                        (x - y).abs() < 1.0e-12,
                        "epoch {i} {sat:?} clock {x} vs {y}"
                    )
                }
                (None, None) => {}
                _ => panic!("epoch {i} {sat:?} clock presence mismatch"),
            }
            match (a.velocity, b.velocity) {
                (Some(x), Some(y)) => {
                    let (xa, yb) = (x.as_array(), y.as_array());
                    for k in 0..3 {
                        assert!((xa[k] - yb[k]).abs() < 1.0e-3, "epoch {i} {sat:?} vel[{k}]");
                    }
                }
                (None, None) => {}
                _ => panic!("epoch {i} {sat:?} velocity presence mismatch"),
            }
            assert_eq!(b.flags, a.flags, "epoch {i} {sat:?} flags");
        }
    }
}

#[test]
fn writer_round_trips_sp3c_position_clock() {
    assert_round_trip(&Sp3::parse(SP3C_FILE.as_bytes()).unwrap());
}

#[test]
fn writer_round_trips_sp3d_multignss_velocity() {
    assert_round_trip(&Sp3::parse(SP3D_FILE.as_bytes()).unwrap());
}

#[test]
fn writer_preserves_satellite_accuracy_codes() {
    let file = SP3C_FILE.replacen("++         0  0", "++         5 17", 1);
    let original = Sp3::parse(file.as_bytes()).expect("parse SP3 accuracy codes");
    assert_eq!(original.header.satellite_accuracy_codes, vec![5, 17]);

    let text = original.to_sp3_string().expect("serialize SP3 product");
    let first_accuracy_line = text
        .lines()
        .find(|line| line.starts_with("++"))
        .expect("written accuracy line");
    assert!(
        first_accuracy_line.starts_with("++         5 17"),
        "writer must preserve non-default accuracy code fields:\n{text}"
    );

    let reparsed = Sp3::parse(text.as_bytes()).expect("reparse written SP3 accuracy codes");
    assert_eq!(
        reparsed.header.satellite_accuracy_codes,
        original.header.satellite_accuracy_codes
    );
    assert_eq!(reparsed, original);
}

fn assert_exact_parse_write_parse_round_trip(file: &str) {
    let original = Sp3::parse(file.as_bytes()).expect("parse source SP3");
    let text = original.to_sp3_string().expect("serialize SP3 product");
    let reparsed = Sp3::parse(text.as_bytes())
        .unwrap_or_else(|err| panic!("reparse written SP3: {err}\n--- written ---\n{text}"));
    assert_eq!(
        reparsed, original,
        "parse -> write -> parse changed product"
    );
}

#[test]
fn writer_pads_required_comment_records_without_injecting_semantic_comments() {
    let no_comment = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
*  2020  6 24  0  0  0.00000000
PG01      1.000000      2.000000      3.000000 999999.999999
EOF
";
    let original = Sp3::parse(no_comment.as_bytes()).expect("parse no-comment SP3");
    assert!(original.comments.is_empty());

    let text = original.to_sp3_string().expect("serialize SP3 product");
    let comments = text
        .lines()
        .filter(|line| line.starts_with("/*"))
        .collect::<Vec<_>>();
    assert_eq!(comments, vec!["/*"; 4]);
    let reparsed = Sp3::parse(text.as_bytes()).expect("reparse padded SP3");
    assert!(reparsed.comments.is_empty());
    assert_exact_parse_write_parse_round_trip(no_comment);
}

#[test]
fn parser_canonicalizes_declared_epoch_count_to_body_count() {
    let mismatched = "\
#cP2020  6 24  0  0  0.00000000       9 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* DECLARED COUNT MISMATCH
*  2020  6 24  0  0  0.00000000
PG01      1.000000      2.000000      3.000000 999999.999999
EOF
";
    let original = Sp3::parse(mismatched.as_bytes()).expect("parse mismatched-count SP3");
    assert_eq!(original.epochs.len(), 1);
    assert_eq!(original.header.num_epochs, original.epochs.len() as u64);

    assert_exact_parse_write_parse_round_trip(mismatched);
}

#[test]
fn writer_round_trips_utc_like_leap_second_epoch_without_hour_24() {
    for (label, expected_system, epoch) in [
        ("UTC", Sp3TimeSystem::Utc, "2016 12 31 23 59 60.00000000"),
        (
            "GLO",
            Sp3TimeSystem::Glonass,
            "2017  1  1  2 59 60.00000000",
        ),
    ] {
        let file = SP3C_FILE
            .replacen("%c G  cc GPS", &format!("%c G  cc {label}"), 1)
            .replacen("*  2020  6 24  0  0  0.00000000", &format!("*  {epoch}"), 1);
        let original = Sp3::parse(file.as_bytes()).expect("parse UTC-like leap-second SP3");
        assert_eq!(original.header.time_system, expected_system);

        let text = original.to_sp3_string().expect("serialize SP3 product");
        assert!(
            text.contains(&format!("#cP{epoch}")),
            "line-1 epoch must preserve the accepted leap-second label for {label}:\n{text}"
        );
        assert!(
            text.contains(&format!("*  {epoch}\n")),
            "epoch line must preserve the accepted leap-second label for {label}:\n{text}"
        );
        assert!(
            !text.contains("2016 12 31 24  0  0.00000000"),
            "writer must not emit hour 24 for {label}:\n{text}"
        );
        assert!(
            text.contains("*  2020  6 24  0 15  0.00000000\n"),
            "ordinary epoch formatting must stay unchanged for {label}:\n{text}"
        );

        let reparsed = Sp3::parse(text.as_bytes())
            .unwrap_or_else(|err| panic!("reparse written {label} leap-second SP3: {err}"));
        assert_eq!(reparsed.epochs, original.epochs);
        assert_eq!(reparsed.header.time_system, expected_system);
    }
}

#[test]
fn writer_is_deterministic() {
    let sp3 = Sp3::parse(SP3D_FILE.as_bytes()).unwrap();
    assert_eq!(
        sp3.to_sp3_string().expect("serialize SP3 product"),
        sp3.to_sp3_string().expect("serialize SP3 product"),
        "byte-identical output"
    );
}

#[test]
fn writer_round_trips_record_flags() {
    let flags_file = "\
#dP2022  1  2  3  4  5.00000000       1 ORBIT IGS20 FIT  TST
## 2191 270245.00000000   300.00000000 59581 0.1281597222222
+    1   G05  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3 FLAGS
*  2022  1  2  3  4  5.00000000
PG05  10000.000000  20000.000000  30000.000000    -50.000000              EP  MP
EOF
";
    let original = Sp3::parse(flags_file.as_bytes()).expect("parse SP3 with all flags");
    let expected = Sp3Flags {
        clock_event: true,
        clock_predicted: true,
        maneuver: true,
        orbit_predicted: true,
    };
    assert_eq!(
        original.state(id(GnssSystem::Gps, 5), 0).unwrap().flags,
        expected
    );

    let text = original.to_sp3_string().expect("serialize SP3 product");
    let p_line = text
        .lines()
        .find(|line| line.starts_with("PG05"))
        .expect("written P record");
    assert_eq!(p_line.as_bytes().get(74), Some(&b'E'));
    assert_eq!(p_line.as_bytes().get(75), Some(&b'P'));
    assert_eq!(p_line.as_bytes().get(78), Some(&b'M'));
    assert_eq!(p_line.as_bytes().get(79), Some(&b'P'));

    let reparsed = Sp3::parse(text.as_bytes()).expect("reparse written SP3 flags");
    assert_eq!(
        reparsed.state(id(GnssSystem::Gps, 5), 0).unwrap().flags,
        expected
    );
}

#[test]
fn writer_emits_velocity_records_for_missing_velocity_cells() {
    let mut sp3 = Sp3::parse(SP3D_FILE.as_bytes()).unwrap();
    let missing_velocity = id(GnssSystem::Galileo, 11);
    let absent_sat = id(GnssSystem::BeiDou, 30);

    {
        let state = sp3.states[0]
            .get_mut(&missing_velocity)
            .expect("fixture state");
        state.velocity = None;
        state.clock_rate_s_s = None;
    }
    sp3.states[0]
        .remove(&absent_sat)
        .expect("fixture absent-sat state");
    sp3.record_accuracy_codes[0].remove(&absent_sat);
    sp3.record_accuracy_codes[0]
        .get_mut(&missing_velocity)
        .expect("fixture velocity accuracy record")
        .v = None;

    let text = sp3.to_sp3_string().expect("serialize SP3 product");
    let lines: Vec<_> = text.lines().collect();
    let data_record_count = lines
        .iter()
        .filter(|line| line.starts_with('P') || line.starts_with('V'))
        .count();
    assert_eq!(
        data_record_count,
        sp3.header.satellites.len() * 2,
        "each header satellite must have a P+V record:\n{text}"
    );

    for (p, v) in [("PG05", "VG05"), ("PE11", "VE11"), ("PC30", "VC30")] {
        let p_idx = lines
            .iter()
            .position(|line| line.starts_with(p))
            .unwrap_or_else(|| panic!("missing {p} in:\n{text}"));
        assert!(
            lines.get(p_idx + 1).is_some_and(|line| line.starts_with(v)),
            "{p} must be followed by {v} in:\n{text}"
        );
    }

    for prefix in ["VE11", "VC30"] {
        let line = lines
            .iter()
            .find(|line| line.starts_with(prefix))
            .unwrap_or_else(|| panic!("missing {prefix} in:\n{text}"));
        let fields: Vec<_> = line.split_whitespace().collect();
        assert_eq!(
            fields.as_slice(),
            &[prefix, "0.000000", "0.000000", "0.000000", "999999.999999"],
            "{prefix} must use the SP3 missing-velocity and bad-clock-rate sentinels"
        );
    }

    let reparsed = Sp3::parse(text.as_bytes()).expect("reparse velocity sentinels");
    let state = reparsed.state(missing_velocity, 0).unwrap();
    assert!(
        state.velocity.is_none(),
        "missing velocity must not reparse as zero velocity"
    );
    assert!(state.clock_rate_s_s.is_none());
    assert!(
        reparsed.state(absent_sat, 0).is_err(),
        "absent satellite must remain absent after P+V sentinel records"
    );
}

#[test]
fn writer_emits_missing_satellite_as_sentinel_not_fabricated() {
    // SP3C epoch 1: G02 is the missing-orbit record (dropped on parse). The
    // writer must re-emit it as the 0,0,0 sentinel, so it re-reads as absent -
    // never a fabricated position.
    let original = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    let text = original.to_sp3_string().expect("serialize SP3 product");
    assert!(
        text.contains("PG02      0.000000      0.000000      0.000000"),
        "absent G02 must be the 0,0,0 missing sentinel:\n{text}"
    );
    let reparsed = Sp3::parse(text.as_bytes()).unwrap();
    assert!(
        reparsed.state(id(GnssSystem::Gps, 2), 1).is_err(),
        "G02 must read back as absent at epoch 1"
    );
    assert!(
        reparsed.state(id(GnssSystem::Gps, 2), 0).is_ok(),
        "G02 is present at epoch 0"
    );
}

#[test]
fn writer_round_trips_a_real_full_day_fixture() {
    // CNES/CLS/GRGS MGEX final - 75 satellites (GPS + Galileo + GLONASS), 96
    // epochs at 15 min. The real-shape correctness bar.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read GRG fixture {path}: {e}"));
    let original = Sp3::parse(&bytes).expect("parse GRG fixture");

    assert_eq!(
        original.header.satellites.len(),
        75,
        "fixture satellite count"
    );
    assert_eq!(original.epochs.len(), 96, "fixture epoch count");

    assert_round_trip(&original);
}

#[test]
fn rejects_position_record_for_undeclared_satellite() {
    // Regression (fuzz sp3_round_trip): an SP3 whose header declares no
    // satellites but whose body carries a G01 position record. Accepting it
    // stored a state the writer (which emits only declared satellites) cannot
    // reproduce, breaking parse/encode/parse round-tripping. The parser must
    // reject the undeclared-satellite record.
    let bytes = include_bytes!(
        "../../../../fuzz/corpus/sp3_round_trip/regression-undeclared-sat-roundtrip"
    );
    let err = super::Sp3::parse(bytes).expect_err("undeclared-satellite SP3 must be rejected");
    match err {
        crate::error::Error::Parse(msg) => {
            assert!(
                msg.contains("not in the header satellite list"),
                "got: {msg}"
            );
        }
        other => panic!("expected a parse error, got {other:?}"),
    }
}

/// `R28` is an extended GLONASS slot that real BKG/IGS products carry. SP3-d
/// defines the identifier as a system letter plus a 2-digit integer 01..99, so
/// `R28` is an ordinary satellite token and its record must be retained in
/// full - its own position and clock, alongside the GPS records, with nothing
/// skipped.
#[test]
fn retains_extended_glonass_slot_position_record() {
    const FILE: &str = "\
#cP2020  6 24  0  0  0.00000000       2 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    3   G01R28G02  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FIXTURE
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
PR28  16000.000000 -21000.000000   6000.000000    222.222222
PG02  -1234.567890   2345.678901  -3456.789012    111.111111
EOF
";
    let sp3 = Sp3::parse(FILE.as_bytes()).expect("R28 is an ordinary SP3 satellite token");
    assert_eq!(sp3.skipped_records, 0, "nothing in this file is skipped");
    assert_eq!(
        sp3.header.satellites,
        vec![
            id(GnssSystem::Gps, 1),
            id(GnssSystem::Glonass, 28),
            id(GnssSystem::Gps, 2)
        ],
        "the declared satellite list keeps R28 in its declared slot"
    );

    let states = sp3.states_at(0).expect("epoch 0 present");
    assert_eq!(states.len(), 3, "all three records are stored");
    assert!(sp3.state(id(GnssSystem::Gps, 1), 0).is_ok());
    assert!(sp3.state(id(GnssSystem::Gps, 2), 0).is_ok());

    // R28's own numbers, not a neighbour's: km -> m and microseconds -> seconds.
    let r28 = sp3
        .state(id(GnssSystem::Glonass, 28), 0)
        .expect("R28 state present");
    assert_eq!(r28.position.x_m, 16000.000000 * 1_000.0);
    assert_eq!(r28.position.y_m, -21000.000000 * 1_000.0);
    assert_eq!(r28.position.z_m, 6000.000000 * 1_000.0);
    assert_eq!(r28.clock_s, Some(222.222222 * 1.0e-6));

    let g01 = sp3.state(id(GnssSystem::Gps, 1), 0).expect("G01 present");
    assert_eq!(g01.position.x_m, 15000.000000 * 1_000.0, "G01 is unchanged");
    let g02 = sp3.state(id(GnssSystem::Gps, 2), 0).expect("G02 present");
    assert_eq!(g02.position.x_m, -1234.567890 * 1_000.0, "G02 is unchanged");
}

/// A satellite declared in the `+` header list but carrying no position record
/// keeps its declaration slot, and the positional `++` accuracy codes stay
/// aligned with it. `R28` is declared here between `G01` and `G02`, so the
/// three codes 5, 9 and 17 belong to those three satellites in that order - no
/// column may be dropped or inherited by a neighbour.
#[test]
fn header_accuracy_codes_stay_aligned_with_every_declared_satellite() {
    const FILE: &str = "\
#cP2020  6 24  0  0  0.00000000       2 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    3   G01R28G02  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  9 17  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FIXTURE
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
PG02  -1234.567890   2345.678901  -3456.789012    111.111111
EOF
";
    let sp3 = Sp3::parse(FILE.as_bytes()).expect("R28 is an ordinary SP3 satellite token");
    assert_eq!(sp3.skipped_records, 0, "nothing in this file is skipped");
    assert_eq!(
        sp3.header.satellites,
        vec![
            id(GnssSystem::Gps, 1),
            id(GnssSystem::Glonass, 28),
            id(GnssSystem::Gps, 2)
        ],
        "the declared list keeps all three satellites in declaration order"
    );
    assert_eq!(
        sp3.header.satellite_accuracy_codes,
        vec![5, 9, 17],
        "every declared satellite keeps its own accuracy column"
    );
    // Only G01 and G02 have position records; a declaration is not a state.
    let states = sp3.states_at(0).expect("epoch 0 present");
    let present: Vec<u8> = states.keys().map(|s| s.prn).collect();
    assert_eq!(
        present,
        vec![1, 2],
        "only the two records present are stored"
    );
    assert!(
        sp3.state(id(GnssSystem::Glonass, 28), 0).is_err(),
        "a declared satellite with no record has no fabricated state"
    );
}

/// A velocity record for a satellite with no position record at that epoch.
///
/// `R28` is a representable satellite token, so the record is read and its raw
/// velocity token is kept. What it is not given is a position: an SP3 `V`
/// record always follows its own `P` record, and with none present there is no
/// orbit to attach the velocity to. Synthesizing one - the geocenter, or a
/// neighbour's - would fabricate an orbit, so the satellite has no state at
/// this epoch, and the record is counted as skipped so the velocity it carried
/// is not dropped silently.
#[test]
fn velocity_only_satellite_keeps_its_raw_record_without_a_fabricated_position() {
    const FILE: &str = "\
#dV2022  1  2  3  4  5.00000000       1 ORBIT IGS20 FIT  TST
## 2191 270245.00000000   300.00000000 59581 0.1281597222222
+    1   G05  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-d FIXTURE
*  2022  1  2  3  4  5.00000000
PG05  10000.000000  20000.000000  30000.000000    -50.000000
VG05  10000.000000 -20000.000000  30000.000000      1.000000
VR28  10000.000000 -20000.000000  30000.000000      1.000000
EOF
";
    let sp3 = Sp3::parse(FILE.as_bytes()).expect("R28 is an ordinary SP3 satellite token");
    assert_eq!(
        sp3.skipped_records, 1,
        "a velocity record with no position record is held nowhere, so it is counted"
    );
    let state = sp3.state(id(GnssSystem::Gps, 5), 0).expect("G05 present");
    let velocity = state.velocity.expect("G05 velocity must be applied");
    assert_eq!(
        velocity.vx_m_s,
        10_000.0 * 0.1,
        "G05 keeps its own velocity"
    );

    // The R28 velocity record is retained in the raw per-epoch velocity tokens.
    assert_eq!(
        sp3.epoch_velocity_tokens[0],
        vec!["G05".to_string(), "R28".to_string()],
        "both velocity records are kept in file order"
    );
    // But no position, and therefore no state, is invented for it.
    assert!(
        sp3.state(id(GnssSystem::Glonass, 28), 0).is_err(),
        "a velocity record alone must not produce a position"
    );
    assert!(!sp3
        .states_at(0)
        .expect("epoch 0 present")
        .contains_key(&id(GnssSystem::Glonass, 28)));
}

/// Regression (fuzz `sp3_round_trip`): a real GBM multi-GNSS file whose unused
/// `+`-header satellite slots are zero-filled with ` 00` (not the canonical
/// `  0`). The parser must treat the all-zero tokens as padding, not as
/// unrepresentable satellites - otherwise they inflate `skipped_records` (to 13
/// here), which the writer (emitting canonical `  0` padding) cannot reproduce,
/// so the reparse diverges on `skipped_records`. Asserts full structural
/// `parse == parse(encode(parse))` equality.
#[test]
fn round_trips_plus_line_padded_with_00_zero_fill() {
    let bytes = include_bytes!("../../../../fuzz/corpus/sp3_round_trip/valid-gbm-bds-trim.sp3");
    let original = Sp3::parse(bytes).expect("GBM fixture must parse");
    assert_eq!(
        original.skipped_records, 0,
        "` 00` zero-fill slots are padding, not skipped satellites"
    );
    let encoded = original.to_sp3_string().expect("serialize SP3 product");
    let reparsed = Sp3::parse(encoded.as_bytes()).expect("re-encoded GBM fixture must reparse");
    assert_eq!(
        reparsed, original,
        "parse -> write -> parse changed product"
    );
}

/// An extended GLONASS slot survives parse -> write -> parse intact.
///
/// `R28` is a satellite the product can name, so the writer must re-emit it:
/// its header declaration, its accuracy column and its record, all with the
/// values it was read with.
#[test]
fn extended_glonass_slot_round_trips_through_the_writer() {
    const FILE: &str = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    2   G01R28  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  7  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FIXTURE
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
PR28  16000.000000 -21000.000000   6000.000000    222.222222
EOF
";
    let original = Sp3::parse(FILE.as_bytes()).expect("R28 is an ordinary SP3 satellite token");
    assert_eq!(original.skipped_records, 0);
    assert_eq!(original.header.satellite_accuracy_codes, vec![5, 7]);

    let encoded = original.to_sp3_string().expect("serialize SP3 product");
    assert!(
        encoded.contains("PR28  16000.000000 -21000.000000   6000.000000    222.222222"),
        "the R28 record must be re-emitted with its own values, got:\n{encoded}"
    );
    assert!(
        encoded.contains("G01R28"),
        "and its header declaration kept, got:\n{encoded}"
    );

    let reparsed = Sp3::parse(encoded.as_bytes()).expect("re-encoded product must reparse");
    assert_eq!(
        reparsed, original,
        "parse -> write -> parse changed the product"
    );
}

/// Regression (fuzz `sp3_round_trip`, scheduled run 30262991024): a product that
/// dropped an unrepresentable satellite re-encodes to a file that carries no
/// trace of it, so the reparse reports no skips while every other field is
/// unchanged.
///
/// The control here is `L09`. SP3-d assigns `Lnn` to Low-Earth Orbiting
/// satellites and says other letters are allowed for other satellite types, so
/// it is a legal SP3 token that names no GNSS constellation - there is no
/// [`GnssSatelliteId`] for it and there should not be one. It is skipped rather
/// than aborting the parse, so serialization cannot re-emit it. The writer must
/// still never *invent* one: a re-encode that re-parses with a skip would mean
/// it emitted a record the parser cannot represent.
#[test]
fn unrepresentable_satellites_are_absent_from_the_re_encoded_product() {
    const FILE: &str = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FIXTURE
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
PL09  16000.000000 -21000.000000   6000.000000    222.222222
EOF
";
    let original = Sp3::parse(FILE.as_bytes()).expect("file with an L09 record must parse");
    assert_eq!(
        original.skipped_records, 1,
        "the L09 record must be counted"
    );

    let encoded = original.to_sp3_string().expect("serialize SP3 product");
    assert!(
        !encoded.contains("L09"),
        "the writer must not re-emit an unrepresentable satellite"
    );

    let reparsed = Sp3::parse(encoded.as_bytes()).expect("re-encoded product must reparse");
    assert_eq!(
        reparsed.skipped_records, 0,
        "a re-encoded product carries nothing the parser cannot represent"
    );

    let mut expected = original;
    expected.skipped_records = 0;
    assert_eq!(
        reparsed, expected,
        "parse -> write -> parse changed the canonical product"
    );
}

/// Regression (fuzz `sp3_round_trip`): a record value carrying more precision
/// than its fixed-column field expresses. `36.019431257` km fits the 14 columns
/// but not the `F14.6` format the writer re-emits it through, so the value came
/// back as `36.019431` and the product silently changed across
/// parse -> write -> parse. Conforming six-decimal values are unaffected.
#[test]
fn rejects_record_values_their_f14_6_field_cannot_re_emit() {
    fn file_with_record(record: &str) -> String {
        format!(
            "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FIXTURE
*  2020  6 24  0  0  0.00000000
{record}
EOF
"
        )
    }

    // Exact coordinate from the scheduled-fuzz artifact, plus the same defect in
    // the clock column.
    for (record, what) in [
        (
            "PG01      1.000000  36.019431257      3.000000    123.456789",
            "coordinate",
        ),
        (
            "PG01      1.000000      2.000000      3.000000   123.4567891",
            "clock",
        ),
    ] {
        let err = Sp3::parse(file_with_record(record).as_bytes())
            .expect_err("an over-precision record value must be rejected");
        assert!(
            matches!(err, Error::Parse(ref message)
                if message.contains(what) && message.contains("F14.6 field")),
            "{record}: {err}"
        );
    }

    // The conforming six-decimal record still parses and round-trips.
    let text = file_with_record("PG01      1.000000  36.019431      3.000000    123.456789");
    let original = Sp3::parse(text.as_bytes()).expect("six-decimal values stay accepted");
    let encoded = original.to_sp3_string().expect("serialize SP3 product");
    let reparsed = Sp3::parse(encoded.as_bytes()).expect("re-encoded product must reparse");
    assert_eq!(
        reparsed, original,
        "parse -> write -> parse changed product"
    );
}

/// A non-finite header start value stays permissive at parse time - exact
/// validation is what rejects it - so the representability guard must let it
/// through. Writing it is where it stops: fixed-column SP3 has no form for a
/// NaN or an infinity, and the writer reports the field instead of filling the
/// columns with something no reader takes back as a start time.
#[test]
fn non_finite_header_start_metadata_stays_permissive_and_is_refused_by_the_writer() {
    let file = [
        "#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST",
        "## 2111             NaN   900.00000000 59024 0.0000000000000",
        "+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000",
        "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000",
        "%i    0    0    0    0      0      0      0      0         0",
        "%i    0    0    0    0      0      0      0      0         0",
        "/* TEST SP3-c FIXTURE",
        "*  2020  6 24  0  0  0.00000000",
        "PG01      1.000000      2.000000      3.000000    123.456789",
        "EOF",
        "",
    ]
    .join("\n");

    let original = Sp3::parse(file.as_bytes()).expect("a non-finite start value stays permissive");
    assert!(original.header.seconds_of_week.is_nan());

    // This case used to assert that the written text was byte-idempotent, which
    // took for granted that the writer would put a non-finite value in a
    // fixed-column field at all. It has no form there: `NaN` in the
    // seconds-of-week columns is not a number any reader takes back as this
    // product's start, and the three characters do not fill the field. The
    // reading side is unchanged - the value is still kept for
    // `validate_exact_sp3` to report - and the writing side now says why.
    assert_eq!(
        original.to_sp3_string(),
        Err(Sp3WriteError::NonFinite {
            field: "seconds-of-week",
        }),
        "a non-finite header value is reported, not written"
    );
}

/// The header line-2 (`##`) values are re-emitted through `F15.8` / `F14.8` /
/// 13-decimal formats, so a value carrying more precision than its own field
/// silently changes across parse -> write -> parse the same way a record value
/// does.
#[test]
fn rejects_header_line2_values_their_field_cannot_re_emit() {
    fn file_with_line2(line2: &str) -> String {
        format!(
            "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
{line2}
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FIXTURE
*  2020  6 24  0  0  0.00000000
PG01      1.000000      2.000000      3.000000    123.456789
EOF
"
        )
    }

    for (line2, what) in [
        (
            "## 2111  4320.123456789   900.00000000 59024 0.0000000000000",
            "seconds-of-week",
        ),
        (
            "## 2111 432000.00000000  900.000000001 59024 0.0000000000000",
            "epoch interval",
        ),
        (
            "## 2111 432000.00000000   900.00000000 59024 0.00000000000001",
            "MJD fraction",
        ),
    ] {
        let err = Sp3::parse(file_with_line2(line2).as_bytes())
            .expect_err("an over-precision header value must be rejected");
        assert!(
            matches!(err, Error::Parse(ref message)
                if message.contains(what) && message.contains("not representable")),
            "{line2}: {err}"
        );
    }

    let text = file_with_line2("## 2111 432000.00000000   900.00000000 59024 0.0000000000000");
    let original = Sp3::parse(text.as_bytes()).expect("conforming header values stay accepted");
    let encoded = original.to_sp3_string().expect("serialize SP3 product");
    let reparsed = Sp3::parse(encoded.as_bytes()).expect("re-encoded product must reparse");
    assert_eq!(
        reparsed, original,
        "parse -> write -> parse changed product"
    );
}

/// The epoch (`*`) record's seconds field is `F11.8` and the writer re-emits the
/// instant through it, so seconds carrying more precision than the field
/// expresses shifted the epoch on re-encode (`0.0000009999` came back as
/// `0.00000100`). Found by the scheduled `sp3_round_trip` fuzz gate.
#[test]
fn rejects_epoch_seconds_the_f11_8_field_cannot_re_emit() {
    fn file_with_epoch(epoch: &str) -> String {
        format!(
            "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FIXTURE
{epoch}
PG01      1.000000      2.000000      3.000000    123.456789
EOF
"
        )
    }

    for epoch in [
        "*  2020  6 24  0  0  0.0000009999",
        "*  2020  6 24  0  0  1.234567891",
    ] {
        let err = Sp3::parse(file_with_epoch(epoch).as_bytes())
            .expect_err("an over-precision epoch seconds must be rejected");
        assert!(
            matches!(err, Error::Parse(ref message)
                if message.contains("epoch seconds") && message.contains("not representable")),
            "{epoch}: {err}"
        );
    }

    // A value the field expresses exactly stays accepted and round-trips.
    let text = file_with_epoch("*  2020  6 24  0  0 12.34567891");
    let original = Sp3::parse(text.as_bytes()).expect("conforming epoch seconds stay accepted");
    let encoded = original.to_sp3_string().expect("serialize SP3 product");
    let reparsed = Sp3::parse(encoded.as_bytes()).expect("re-encoded product must reparse");
    assert_eq!(
        reparsed, original,
        "parse -> write -> parse changed product"
    );
}

fn grg_final_product() -> Sp3 {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let bytes = std::fs::read(path).expect("read committed SP3 fixture");
    Sp3::parse(&bytes).expect("parse committed SP3 fixture")
}

/// `epochs` is public; a product whose epoch list has been extended past its
/// node table must still produce a reach rather than index past the table.
#[test]
fn stencil_reach_tolerates_epochs_beyond_the_node_table() {
    use super::continuity::StencilExtent;

    let mut product = grg_final_product();
    let reach_before = StencilExtent::for_sp3(&product).expect("product stencil");
    let last = *product.epochs.last().expect("fixture has epochs");
    product.epochs.push(last);
    let reach_after =
        StencilExtent::for_sp3(&product).expect("an extended epoch list must not panic");
    assert_eq!(reach_after, reach_before);
}

/// A uniformly sampled product's reach is eleven header intervals: ten for the
/// window span plus one for the served extrapolation past a run.
#[test]
fn stencil_reach_of_a_uniform_product_is_eleven_intervals() {
    use super::continuity::StencilExtent;
    use super::interp::NEVILLE_POINTS;

    let dense = grg_final_product();
    assert_eq!(dense.header.epoch_interval_s, 900.0);
    let reach = StencilExtent::for_sp3(&dense).expect("dense product stencil");
    assert_eq!(reach.before_s(), NEVILLE_POINTS as f64 * 900.0);
    assert_eq!(reach.after_s(), NEVILLE_POINTS as f64 * 900.0);
}

/// The reach follows the sparsest satellite's own node series, not the header
/// interval, because the interpolator selects nodes per satellite.
#[test]
fn stencil_reach_follows_the_sparsest_satellite() {
    use super::continuity::StencilExtent;

    let dense = grg_final_product();
    let dense_reach = StencilExtent::for_sp3(&dense).expect("dense product stencil");

    // Thin one satellite to every other epoch: its nodes are 1,800 s apart, so
    // its widest 11-node window spans 18,000 s and a query served one spacing
    // past it reaches a node 19,800 s away.
    let mut sparse = dense.clone();
    let sat = sparse.satellites()[0];
    for idx in (1..sparse.interp_raw.len()).step_by(2) {
        sparse.interp_raw[idx].remove(&sat);
    }
    let sparse_reach = StencilExtent::for_sp3(&sparse).expect("sparse product stencil");
    assert!(sparse_reach.before_s() > dense_reach.before_s());
    assert_eq!(sparse_reach.before_s(), 10.0 * 1_800.0 + 1_800.0);
    assert_eq!(sparse_reach.after_s(), sparse_reach.before_s());
}

/// Every node that moves a query served one spacing past the run lies inside
/// the reported reach.
///
/// This drives the real interpolator rather than an injected report. A node
/// counts as selected if perturbing it by one meter moves the interpolated
/// position at all. The query sits half a spacing past the last node, which
/// the interpolator serves by extrapolation, so the window is the run's final
/// eleven nodes and the farthest of them is ten and a half spacings back.
#[test]
fn every_node_that_moves_an_extrapolated_run_end_query_is_inside_the_reported_reach() {
    use super::continuity::StencilExtent;
    use super::interp::NEVILLE_POINTS;

    let product = extrapolating(grg_final_product());
    let stencil = StencilExtent::for_sp3(&product).expect("product stencil");
    let sat = product.satellites()[0];
    let nodes = product.epochs_j2000_seconds();
    let n = nodes.len();
    let spacing_s = nodes[n - 1] - nodes[n - 2];
    let query_s = nodes[n - 1] + 0.5 * spacing_s;

    let baseline = product
        .position_at_j2000_seconds(sat, query_s)
        .expect("a query half a spacing past the last node is served")
        .position;

    let mut moved = Vec::new();
    for idx in 0..n {
        let mut perturbed = product.clone();
        let Some(raw) = perturbed.interp_raw[idx].get_mut(&sat) else {
            continue;
        };
        raw.km[0] += 1.0e-3;
        let shifted = perturbed
            .position_at_j2000_seconds(sat, query_s)
            .expect("perturbed interpolation")
            .position;
        if shifted != baseline {
            moved.push(idx);
        }
    }
    assert_eq!(
        moved.len(),
        NEVILLE_POINTS,
        "the run-end stencil should select the last {NEVILLE_POINTS} nodes, got {moved:?}"
    );
    for idx in moved {
        let distance_s = query_s - nodes[idx];
        assert!(
            distance_s <= stencil.before_s(),
            "node {idx}, {distance_s:.0} s before the query, moves it but sits outside the reported reach of {:.0} s",
            stencil.before_s()
        );
    }
}

/// A run with irregular gaps spans more than eleven nominal spacings.
///
/// The nominal spacing is the smallest gap, and a run tolerates gaps up to 1.5
/// times that. Eleven nodes at 0, 600, 1500, 2400, ..., 8700 s have a nominal
/// spacing of 600 s but span 8,700 s, and a query 300 s past the last node is
/// served with all eleven selected, so the first node sits 9,000 s from the
/// query. A reach of eleven nominal spacings (6,600 s) would let a window
/// verdict accept a defect on that node.
#[test]
fn stencil_reach_covers_an_irregular_run_wider_than_eleven_nominal_spacings() {
    use super::continuity::StencilExtent;

    let mut product = {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
        );
        let bytes = std::fs::read(path).expect("read committed CODE product");
        extrapolating(Sp3::parse(&bytes).expect("parse committed CODE product"))
    };
    assert_eq!(product.header.epoch_interval_s, 300.0);
    let sat = product.satellites()[0];
    let keep: [usize; 11] = [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29];
    for idx in 0..product.interp_raw.len() {
        if !keep.contains(&idx) {
            product.interp_raw[idx].remove(&sat);
        }
    }
    let nodes = product.epochs_j2000_seconds();
    let query_s = nodes[0] + 9_000.0;

    let stencil = StencilExtent::for_sp3(&product).expect("product stencil");
    assert!(
        stencil.before_s() >= 9_000.0,
        "reach {:.0} s does not cover a selected node 9,000 s from a served query",
        stencil.before_s()
    );

    let baseline = product
        .position_at_j2000_seconds(sat, query_s)
        .expect("a query 300 s past the last node is served")
        .position;
    let mut perturbed = product.clone();
    perturbed.interp_raw[0]
        .get_mut(&sat)
        .expect("first node kept")
        .km[2] += 1.0e-3;
    let shifted = perturbed
        .position_at_j2000_seconds(sat, query_s)
        .expect("perturbed interpolation")
        .position;
    assert_ne!(
        shifted, baseline,
        "the first node is selected for this query"
    );
}

/// A position query outside a satellite's records is refused unless the caller states
/// the extrapolation, which reaches 900 s and gives the state the solves take.
#[test]
fn queries_outside_the_records_need_a_stated_extrapolation() {
    let product = grg_final_product();
    let stated = extrapolating(product.clone());
    let sat = product.satellites()[0];
    let nodes = product.epochs_j2000_seconds();
    let (first, last) = (nodes[0], nodes[nodes.len() - 1]);

    for query in [first, last, first + 450.0] {
        assert!(!product.is_extrapolated_at_j2000_seconds(sat, query));
        assert_eq!(
            product.position_at_j2000_seconds(sat, query).unwrap(),
            stated.position_at_j2000_seconds(sat, query).unwrap()
        );
    }
    for query in [first - 900.0, first - 0.5, last + 0.5, last + 900.0] {
        assert!(product.is_extrapolated_at_j2000_seconds(sat, query));
        assert_eq!(
            product.position_at_j2000_seconds(sat, query),
            Err(Error::EpochOutOfRange)
        );
        let state = stated
            .position_at_j2000_seconds(sat, query)
            .expect("stated extrapolation");
        assert_eq!(product.state_at_j2000_seconds(sat, query), Ok(state));
    }
    for query in [first - 900.5, last + 900.5] {
        for product in [&product, &stated] {
            assert_eq!(
                product.position_at_j2000_seconds(sat, query),
                Err(Error::EpochOutOfRange)
            );
        }
    }
}

fn extrapolating(product: Sp3) -> Sp3 {
    let options = product.interpolation_options().with_extrapolate(true);
    product.with_interpolation_options(options)
}

fn gapped_g01_product() -> Sp3 {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GAP_G01_20201760000_15M.sp3"
    );
    let bytes = std::fs::read(path).expect("read committed gapped SP3 fixture");
    Sp3::parse(&bytes).expect("parse gapped SP3 fixture")
}

/// Midpoint of the G01 hole in `GAP_G01_20201760000_15M.sp3`, seconds since
/// J2000: the 07:15 and 10:15 nodes bracket it at 646_254_900 and 646_265_700.
const GAP_G01_MID_HOLE_J2000_S: f64 = 646_260_300.0;

#[test]
fn interpolation_options_reject_a_factor_that_would_split_every_run() {
    assert!(Sp3InterpolationOptions::new(1.0).is_err());
    assert!(Sp3InterpolationOptions::new(0.5).is_err());
    assert!(Sp3InterpolationOptions::new(f64::NAN).is_err());
    assert!(Sp3InterpolationOptions::new(f64::INFINITY).is_err());
    assert_eq!(
        Sp3InterpolationOptions::new(DEFAULT_GAP_THRESHOLD_FACTOR).unwrap(),
        Sp3InterpolationOptions::default()
    );
    assert_eq!(DEFAULT_GAP_THRESHOLD_FACTOR, 1.5);
}

#[test]
fn a_product_parses_with_the_default_gap_threshold_and_keeps_it_out_of_equality() {
    let default = gapped_g01_product();
    assert_eq!(
        default.interpolation_options(),
        Sp3InterpolationOptions::default()
    );

    let wide = gapped_g01_product()
        .with_interpolation_options(Sp3InterpolationOptions::new(13.0).unwrap());
    assert_eq!(wide.interpolation_options().gap_threshold_factor(), 13.0);
    // The policy is not product content: same records, equal products.
    assert_eq!(wide, default);
    // And it is not SP3 text either: a text round trip yields the default.
    let encoded = wide.to_sp3_string().expect("serialize SP3 product");
    let reparsed = Sp3::parse(encoded.as_bytes()).expect("reparse");
    assert_eq!(
        reparsed.interpolation_options(),
        Sp3InterpolationOptions::default()
    );
}

#[test]
fn a_wider_gap_threshold_bridges_a_hole_the_default_refuses() {
    let g01 = id(GnssSystem::Gps, 1);
    let g02 = id(GnssSystem::Gps, 2);
    let default = gapped_g01_product();
    // The hole is twelve nominal spacings wide; 13 bridges it, 1.5 does not.
    let wide = gapped_g01_product()
        .with_interpolation_options(Sp3InterpolationOptions::new(13.0).unwrap());

    assert_eq!(
        default.position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S),
        Err(Error::EpochOutOfRange)
    );
    let bridged = wide
        .position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S)
        .expect("a run that tolerates the hole serves its midpoint");
    assert!(bridged.position.x_m.is_finite());

    // A satellite without a hole selects the same nodes under either policy.
    let contiguous_query = GAP_G01_MID_HOLE_J2000_S + 450.0;
    let want = default
        .position_at_j2000_seconds(g02, contiguous_query)
        .unwrap();
    let got = wide
        .position_at_j2000_seconds(g02, contiguous_query)
        .unwrap();
    assert_eq!(got.position.x_m.to_bits(), want.position.x_m.to_bits());
    assert_eq!(got.position.y_m.to_bits(), want.position.y_m.to_bits());
    assert_eq!(got.position.z_m.to_bits(), want.position.z_m.to_bits());

    // The cached and mapped interpolants built from the product carry the
    // policy too and reproduce parsed Sp3 bit for bit.
    let cached = PreciseEphemerisInterpolant::from_sp3(&wide);
    assert_eq!(cached.interpolation_options().gap_threshold_factor(), 13.0);
    let via_cache = cached
        .position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S)
        .expect("cached wide interpolant bridges the hole");
    assert_eq!(
        via_cache.position.as_array().map(f64::to_bits),
        bridged.position.as_array().map(f64::to_bits)
    );
    assert_eq!(
        via_cache.clock_s.map(f64::to_bits),
        bridged.clock_s.map(f64::to_bits)
    );
    let mapped = super::MmapPreciseEphemerisInterpolant::from_vec(
        cached.to_mmap_store_bytes().expect("serialize wide store"),
    )
    .expect("open wide store");
    let via_mapped = mapped
        .position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S)
        .expect("mapped wide interpolant bridges the hole");
    assert_eq!(
        via_mapped.position.as_array().map(f64::to_bits),
        bridged.position.as_array().map(f64::to_bits)
    );
    assert_eq!(
        via_mapped.clock_s.map(f64::to_bits),
        bridged.clock_s.map(f64::to_bits)
    );
    assert!(PreciseEphemerisInterpolant::from_sp3(&default)
        .position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S)
        .is_err());
}

#[test]
fn stencil_reach_follows_the_gap_threshold() {
    use super::continuity::StencilExtent;

    let default = gapped_g01_product();
    let reach = StencilExtent::for_sp3(&default).expect("gapped product stencil");
    // Every run is uniform at 900 s: ten steps plus one nominal spacing.
    assert_eq!(reach.before_s(), 11.0 * 900.0);

    let wide = gapped_g01_product()
        .with_interpolation_options(Sp3InterpolationOptions::new(13.0).unwrap());
    let reach = StencilExtent::for_sp3(&wide).expect("bridged product stencil");
    // G01's run now spans the hole: nine 900 s steps, one 10,800 s step, plus
    // one nominal spacing.
    assert_eq!(reach.before_s(), 9.0 * 900.0 + 10_800.0 + 900.0);
    assert_eq!(reach.after_s(), reach.before_s());
}

#[test]
fn continuity_options_carry_the_default_interpretation_policy() {
    use super::continuity::{ContinuityOptions, OrbitClass};

    assert_eq!(
        ContinuityOptions::new(None, Some(1.0))
            .unwrap()
            .interpolation,
        Sp3InterpolationOptions::default()
    );
    assert_eq!(
        ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss).interpolation,
        Sp3InterpolationOptions::default()
    );
    let wide = Sp3InterpolationOptions::new(13.0).unwrap();
    assert_eq!(
        ContinuityOptions::new(None, Some(1.0))
            .unwrap()
            .with_interpolation_options(wide)
            .interpolation,
        wide
    );
}

#[test]
fn the_hold_out_replay_reads_nodes_under_the_continuity_options_policy() {
    use super::continuity::{
        assess_continuity, ContinuityDefect, ContinuityOptions, UntestedSampleReason,
    };

    let g01 = id(GnssSystem::Gps, 1);
    let samples = gapped_g01_product().precise_ephemeris_samples();
    // The 07:15 node is the last one before the hole. Held out, it has retained
    // nodes on one side only under the default policy: its prediction is an
    // extrapolation that misses the undisturbed record by more than 20 m, so the
    // sample is not judged. Once the retained series bridges the hole there are
    // nodes on both sides, and it is.
    let hole_edge_j2000_s = 646_254_900.0;
    let at_edge = |factor: f64| {
        let options = ContinuityOptions::new(None, Some(1.0))
            .unwrap()
            .with_interpolation_options(Sp3InterpolationOptions::new(factor).unwrap());
        let assessment = assess_continuity(&samples, &options).unwrap();
        let residual_m = assessment
            .report
            .defects
            .iter()
            .find_map(|defect| match defect {
                ContinuityDefect::HoldOutResidual {
                    sat,
                    epoch_j2000_s,
                    residual_m,
                    ..
                } if *sat == g01 && *epoch_j2000_s == hole_edge_j2000_s => Some(*residual_m),
                _ => None,
            });
        let untested = assessment
            .untested
            .iter()
            .find(|sample| sample.sat == g01 && sample.epoch_j2000_s == hole_edge_j2000_s)
            .map(|sample| sample.reason);
        let held_out = assessment.report.residuals_checked + assessment.report.residuals_skipped;
        (held_out, residual_m, untested)
    };

    let (held_out_default, residual_default, untested_default) =
        at_edge(DEFAULT_GAP_THRESHOLD_FACTOR);
    let (held_out_wide, residual_wide, untested_wide) = at_edge(13.0);
    // Same held-out set, different retained windows.
    assert_eq!(held_out_default, held_out_wide);
    assert_eq!(residual_default, None);
    assert_eq!(untested_default, Some(UntestedSampleReason::OutsideNodes));
    assert_eq!(untested_wide, None);
    let residual_wide = residual_wide.expect("the residual exceeds 1 m");
    assert!(residual_wide < 5.0, "{residual_wide}");
}

#[test]
fn a_samples_source_takes_the_policy_directly_and_hands_it_to_a_cached_interpolant() {
    let g01 = id(GnssSystem::Gps, 1);
    let product = gapped_g01_product();
    let samples = product.precise_ephemeris_samples();
    let wide = Sp3InterpolationOptions::new(13.0).unwrap();

    let source = PreciseEphemerisSamples::from_samples(samples.iter().copied()).unwrap();
    assert_eq!(
        source.interpolation_options(),
        Sp3InterpolationOptions::default()
    );
    let default = product.position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S);
    assert_eq!(default, Err(Error::EpochOutOfRange));
    assert_eq!(
        source.position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S),
        default
    );
    let narrow = Sp3InterpolationOptions::new(1.25).unwrap();
    assert_eq!(
        source
            .clone()
            .with_interpolation_options(narrow)
            .position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S),
        Err(Error::EpochOutOfRange)
    );
    let source = source.with_interpolation_options(wide);
    assert_eq!(source.interpolation_options(), wide);
    let from_source = source
        .position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S)
        .expect("a samples source honours its own policy");
    let from_product = product
        .with_interpolation_options(wide)
        .position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S)
        .unwrap();
    assert_eq!(from_source, from_product);

    // A cached interpolant built from the source inherits it.
    let cached = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&source);
    assert_eq!(cached.interpolation_options(), wide);
    let from_cached = cached
        .position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S)
        .expect("the cached interpolant inherits the source policy");
    assert_eq!(
        from_cached.position.x_m.to_bits(),
        from_source.position.x_m.to_bits()
    );
    assert_eq!(
        from_cached.position.y_m.to_bits(),
        from_source.position.y_m.to_bits()
    );
    assert_eq!(
        from_cached.position.z_m.to_bits(),
        from_source.position.z_m.to_bits()
    );

    // Built from raw samples, it starts at the default like any other source.
    let from_raw = PreciseEphemerisInterpolant::from_samples(samples).unwrap();
    assert_eq!(
        from_raw.interpolation_options(),
        Sp3InterpolationOptions::default()
    );
    assert_eq!(
        from_raw.position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S),
        default
    );
}

#[test]
fn a_cached_interpolant_can_override_the_product_policy() {
    let g01 = id(GnssSystem::Gps, 1);
    let wide = Sp3InterpolationOptions::new(13.0).unwrap();
    let default = gapped_g01_product();

    let overridden =
        PreciseEphemerisInterpolant::from_sp3(&default).with_interpolation_options(wide);
    assert_eq!(overridden.interpolation_options(), wide);
    let got = overridden
        .position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S)
        .expect("the override bridges the hole");
    let want = PreciseEphemerisInterpolant::from_sp3(&default.with_interpolation_options(wide))
        .position_at_j2000_seconds(g01, GAP_G01_MID_HOLE_J2000_S)
        .unwrap();
    assert_eq!(got.position.x_m.to_bits(), want.position.x_m.to_bits());
    assert_eq!(got.position.y_m.to_bits(), want.position.y_m.to_bits());
    assert_eq!(got.position.z_m.to_bits(), want.position.z_m.to_bits());
}

#[test]
fn merge_output_carries_the_default_policy() {
    use super::combine::{merge, MergeCombine, MergeOptions, MergePrecedenceScope};

    let wide = gapped_g01_product()
        .with_interpolation_options(Sp3InterpolationOptions::new(13.0).unwrap());
    let options = MergeOptions {
        combine: MergeCombine::Precedence,
        precedence_scope: MergePrecedenceScope::Cell,
        min_agree: 1,
        ..MergeOptions::default()
    };
    let (merged, _report) = merge(&[wide], &options).expect("merge one configured source");
    assert_eq!(
        merged.interpolation_options(),
        Sp3InterpolationOptions::default()
    );
    assert_eq!(
        merged.position_at_j2000_seconds(id(GnssSystem::Gps, 1), GAP_G01_MID_HOLE_J2000_S),
        Err(Error::EpochOutOfRange)
    );
}

#[test]
fn nodes_admitted_too_far_from_the_query_to_stay_distinct_are_an_error_not_a_panic() {
    use super::interp::interpolate_precise_state;

    let g01 = id(GnssSystem::Gps, 1);
    // Eleven nodes a second apart and one 1e100 s away. A factor of f64::MAX
    // admits the far node into the run; measured from a query of 5e99 the near
    // nodes in the window coincide, and Neville divides by zero.
    let x = [
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1e100,
    ];
    let k = [26_000.0; 12];
    let query = 5e99;
    assert_eq!(
        interpolate_precise_state(
            g01,
            &x,
            &k,
            &k,
            &k,
            &[],
            query,
            DEFAULT_GAP_THRESHOLD_FACTOR
        ),
        Err(Error::EpochOutOfRange)
    );
    let widest = Sp3InterpolationOptions::new(f64::MAX).unwrap();
    match interpolate_precise_state(
        g01,
        &x,
        &k,
        &k,
        &k,
        &[],
        query,
        widest.gap_threshold_factor(),
    ) {
        Err(Error::InvalidInput(message)) => assert!(message.contains("not distinct"), "{message}"),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn sp3_records_ep_and_ev_skips_and_refuses_unrecognized_lines() {
    let file_with_corr = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 259200.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FIXTURE
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
EPG01       100       100       100         100
EVG01       100       100       100         100
EOF
";
    let sp3 = Sp3::parse(file_with_corr.as_bytes()).expect("file with EP/EV records must parse");
    assert_eq!(
        sp3.skipped_records, 2,
        "EP and EV records must be counted in skipped_records"
    );

    let file_with_bogus = file_with_corr.replace("EOF", "BOGUS LINE\nEOF");
    assert!(
        Sp3::parse(file_with_bogus.as_bytes()).is_err(),
        "unrecognized line must be refused"
    );
}

#[test]
fn sp3_refuses_epoch_line_with_abutting_fields() {
    // Month 6 and day 24 run together without the format-mandated blank separator (" 624").
    // Abutting fields straddle the fixed layout columns and reduce the whitespace token count
    // in the compact fallback, failing both parsers.
    let baseline = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 259200.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc ccccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
EOF
";
    assert!(
        Sp3::parse(baseline.as_bytes()).is_ok(),
        "baseline with properly separated fields must parse"
    );

    let bad = baseline.replace(
        "*  2020  6 24  0  0  0.00000000",
        "*  2020 624  0  0  0.00000000",
    );
    assert_parse_error_contains(&bad, "epoch");
}

#[test]
fn sp3_compact_epoch_line_compatibility() {
    // Conforming compact format with single space delimiters (* 2020 6 24 0 0 0.00000000)
    // succeeds via whitespace fallback when fixed columns do not match.
    let compact = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 259200.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc ccccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
* 2020 6 24 0 0 0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
EOF
";
    let sp3 = Sp3::parse(compact.as_bytes()).expect("compact epoch line must parse via fallback");
    assert_eq!(sp3.epochs.len(), 1);
}

#[test]
fn sp3_retains_clock_only_record_with_absent_orbit() {
    let file = "\
#dV2022  1  2  3  4  5.00000000       1 ORBIT IGS20 FIT  TST
## 2191  11045.00000000   300.00000000 59581 0.1278356481481
+    2   G01G02  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
*  2022  1  2  3  4  5.00000000
PG01  10000.000000  20000.000000  30000.000000    -50.000000
VG01  10000.000000 -20000.000000  30000.000000      1.000000
PG02      0.000000      0.000000      0.000000    123.456789
VG02      0.000000      0.000000      0.000000      2.500000
EOF
";
    let sp3 = Sp3::parse(file.as_bytes()).expect("parse SP3 with clock-only satellite");
    assert_eq!(
        sp3.skipped_records, 0,
        "retained clock-only record must not be counted as skipped"
    );

    let g01 = id(GnssSystem::Gps, 1);
    let g02 = id(GnssSystem::Gps, 2);

    // G01 has valid orbit and clock
    assert!(sp3.state(g01, 0).is_ok());

    // G02 has absent orbit: state() returns UnknownSatellite
    assert!(
        matches!(sp3.state(g02, 0), Err(Error::UnknownSatellite(sat)) if sat == g02),
        "absent orbit must not produce a valid Sp3State"
    );
    assert!(!sp3.states_at(0).expect("states_at").contains_key(&g02));

    // G02 clock-only record is retained and accessible
    let clock_rec = sp3.clock_record(g02, 0).expect("clock_record for G02");
    assert_eq!(clock_rec.clock_us, 123.456789);
    assert!((clock_rec.clock_s - 123.456789 * US_TO_S).abs() < 1e-15);
    assert_eq!(clock_rec.clock_rate_raw, Some(2.5));
    assert!(
        clock_rec.velocity.is_none(),
        "absent velocity sentinel must not fabricate velocity"
    );

    let records_at = sp3.clock_records_at(0).expect("clock_records_at");
    assert_eq!(records_at.get(&g02), Some(&clock_rec));

    // Writer re-emits clock-only satellite as missing orbit sentinel with numeric clock and rate
    let text = sp3.to_sp3_string().expect("serialize SP3 product");
    assert!(
        text.contains("PG02      0.000000      0.000000      0.000000    123.456789"),
        "writer must preserve clock-only record with 0,0,0 orbit sentinel and numeric clock:\n{text}"
    );
    assert!(
        text.contains("VG02      0.000000      0.000000      0.000000      2.500000"),
        "writer must preserve paired velocity line with 0,0,0 velocity sentinel and numeric clock rate:\n{text}"
    );

    let reparsed = Sp3::parse(text.as_bytes()).expect("reparse written clock-only record");
    assert_eq!(
        reparsed, sp3,
        "full product equality must survive write/parse round trip"
    );
}

#[test]
fn sp3_true_zero_clock_distinct_from_absent_clock() {
    let file = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 259200.00000000   900.00000000 59024 0.0000000000000
+    2   G01G02  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
*  2020  6 24  0  0  0.00000000
PG01      0.000000      0.000000      0.000000      0.000000
PG02      0.000000      0.000000      0.000000 999999.999999
EOF
";
    let sp3 = Sp3::parse(file.as_bytes()).expect("parse zero clock and absent clock");
    assert_eq!(sp3.skipped_records, 0);

    let g01 = id(GnssSystem::Gps, 1);
    let g02 = id(GnssSystem::Gps, 2);

    // G01 has a genuine 0.0 us clock estimate; it is retained
    let rec01 = sp3.clock_record(g01, 0).expect("G01 has true zero clock");
    assert_eq!(rec01.clock_us, 0.0);
    assert_eq!(rec01.clock_s, 0.0);

    // G02 has 999999.999999 missing-clock sentinel; it is absent, not retained
    assert!(sp3.clock_record(g02, 0).is_err());
    assert!(sp3.state(g01, 0).is_err());
    assert!(sp3.state(g02, 0).is_err());

    let text = sp3.to_sp3_string().expect("serialize SP3 product");
    assert!(
        text.contains("PG01      0.000000      0.000000      0.000000      0.000000"),
        "true zero clock must be preserved:\n{text}"
    );
    assert!(
        text.contains("PG02      0.000000      0.000000      0.000000 999999.999999"),
        "absent clock must be re-emitted as missing sentinel:\n{text}"
    );

    let reparsed = Sp3::parse(text.as_bytes()).expect("reparse written product");
    assert_eq!(reparsed, sp3);
}

#[test]
fn sp3_clock_only_record_preserves_flags() {
    let file = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 259200.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
*  2020  6 24  0  0  0.00000000
PG01      0.000000      0.000000      0.000000    123.456789              EP
EOF
";
    let sp3 = Sp3::parse(file.as_bytes()).expect("parse clock-only record with flags");
    let g01 = id(GnssSystem::Gps, 1);
    let rec = sp3.clock_record(g01, 0).expect("G01 clock record");
    assert!(rec.flags.clock_event, "E flag must be parsed");
    assert!(rec.flags.clock_predicted, "P clock flag must be parsed");
    assert!(!rec.flags.maneuver, "M flag is not set");
    assert!(!rec.flags.orbit_predicted, "orbit P flag is not set");

    let summary = sp3.prediction_summary();
    assert_eq!(
        summary.epochs[0].clock_predicted_satellites,
        vec![g01],
        "prediction_summary must include clock-predicted satellites from clock-only records"
    );

    let text = sp3.to_sp3_string().expect("serialize SP3 product");
    let line = text
        .lines()
        .find(|l| l.starts_with("PG01"))
        .expect("PG01 line in output");
    assert_eq!(
        &line[74..76],
        "EP",
        "clock event and clock predicted flags must be preserved at 1-based columns 75..76 (0-based offsets 74..75):\n{line}"
    );

    let reparsed = Sp3::parse(text.as_bytes()).expect("reparse written product");
    assert_eq!(reparsed, sp3);
}

#[test]
fn sp3_sentinel_for_both_absent() {
    let file = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 259200.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
*  2020  6 24  0  0  0.00000000
PG01      0.000000      0.000000      0.000000 999999.999999
EOF
";
    let sp3 = Sp3::parse(file.as_bytes()).expect("parse missing orbit and missing clock sentinel");
    let g01 = id(GnssSystem::Gps, 1);

    assert_eq!(
        sp3.skipped_records, 0,
        "standard missing sentinel is not a skip"
    );
    assert!(sp3.state(g01, 0).is_err());
    assert!(sp3.clock_record(g01, 0).is_err());
    assert!(sp3
        .clock_records_at(0)
        .expect("clock_records_at")
        .is_empty());

    let text = sp3.to_sp3_string().expect("serialize SP3 product");
    assert!(
        text.contains("PG01      0.000000      0.000000      0.000000 999999.999999"),
        "missing satellite must re-emit missing sentinel:\n{text}"
    );

    let reparsed = Sp3::parse(text.as_bytes()).expect("reparse written product");
    assert_eq!(reparsed, sp3);
}

#[test]
fn sp3_clock_only_record_does_not_interpolate_orbit() {
    let file = "\
#cP2020  6 24  0  0  0.00000000       2 ORBIT IGS14 FIT  TST
## 2111 259200.00000000   900.00000000 59024 0.0000000000000
+    2   G01G02  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
PG02      0.000000      0.000000      0.000000    100.000000
*  2020  6 24  0 15  0.00000000
PG01  15100.000000 -20100.000000   5100.000000    124.456789
PG02      0.000000      0.000000      0.000000    101.000000
EOF
";
    let sp3 = Sp3::parse(file.as_bytes()).expect("parse SP3 multi-epoch fixture");
    let g01 = id(GnssSystem::Gps, 1);
    let g02 = id(GnssSystem::Gps, 2);

    // G01 has valid orbit states and nodes
    assert!(sp3.state(g01, 0).is_ok());
    assert!(sp3.state(g01, 1).is_ok());
    assert!(sp3.interp_raw[0].contains_key(&g01));
    assert!(sp3.interp_raw[1].contains_key(&g01));
    // Two orbit nodes are fewer than the eleven the interpolator takes, so
    // G01 is refused by count - it has nodes, where G02 below has none.
    assert!(matches!(
        sp3.position(g01, sp3.epochs[0]),
        Err(Error::InsufficientPreciseNodes { sat, nodes: 2, required: 11 }) if sat == g01
    ));

    // G02 has only clock records: never creates an interpolation node or valid orbit state
    assert!(sp3.clock_record(g02, 0).is_ok());
    assert!(sp3.clock_record(g02, 1).is_ok());
    assert!(sp3.state(g02, 0).is_err());
    assert!(sp3.state(g02, 1).is_err());
    assert!(
        !sp3.interp_raw[0].contains_key(&g02),
        "clock-only record must never populate interp_raw node at epoch 0"
    );
    assert!(
        !sp3.interp_raw[1].contains_key(&g02),
        "clock-only record must never populate interp_raw node at epoch 1"
    );

    // Orbit interpolation for G02 must fail as UnknownSatellite, never interpolating (0,0,0)
    let interp_res = sp3.position(g02, sp3.epochs[0]);
    assert!(
        matches!(interp_res, Err(Error::UnknownSatellite(sat)) if sat == g02),
        "orbit interpolation must fail for satellite with only clock records; got {interp_res:?}"
    );
}

// --- retained header descriptors --------------------------------------------

/// A whole SP3 header record is 60 columns. A fixture that drifts off that
/// silently moves every field after the drift, so the retention tests below
/// would be reading the wrong columns and still pass.
fn assert_header_records_are_60_columns(text: &str) {
    for line in text.lines() {
        if line.starts_with("%c") || line.starts_with("%f") || line.starts_with("%i") {
            assert_eq!(line.len(), 60, "header record is not 60 columns: {line:?}");
        }
    }
}

#[test]
fn test_header_retention_mixed_g_bases_roundtrip() {
    let fixture = "\
#dP2026  9 22  0  0  0.00000000       1 MIXED IGS20 FIT  COD
## 2437 172800.00000000   900.00000000 61305 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  2.0000000  1.500000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST MIXED G FIXTURE
*  2026  9 22  0  0  0.00000000
PG01 -11044.805800 -10475.672350  21929.418200    189.163300
EOF
";
    assert_header_records_are_60_columns(fixture);
    let sp3 = Sp3::parse(fixture.as_bytes()).expect("parse test fixture");
    let h = &sp3.header;
    assert_eq!(h.data_used.as_deref(), Some("MIXED"));
    assert_eq!(h.file_type.as_deref(), Some("G"));
    assert_eq!(h.pos_vel_base, Some(2.0));
    assert_eq!(h.clock_rate_base, Some(1.5));
    assert_eq!(h.agency, "COD");

    // Round-trip preserves all header retention fields
    assert_round_trip(&sp3);

    // Exact emitted text checks
    let emitted = sp3.to_sp3_string().expect("serialize SP3 product");
    assert_header_records_are_60_columns(&emitted);
    let l1 = emitted.lines().next().expect("line 1");
    assert_eq!(
        l1,
        "#dP2026  9 22  0  0  0.00000000       1 MIXED IGS20 FIT  COD"
    );
    assert_eq!(l1.len(), 60, "line 1 exact width 60");

    let l_pc = emitted
        .lines()
        .find(|l| l.starts_with("%c"))
        .expect("%c line");
    assert_eq!(
        l_pc,
        "%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc"
    );

    let l_pf = emitted
        .lines()
        .find(|l| l.starts_with("%f"))
        .expect("%f line");
    assert_eq!(
        l_pf,
        "%f  2.0000000  1.500000000  0.00000000000  0.000000000000000"
    );
}

#[test]
fn test_header_retention_merge_preserves_metadata() {
    let f1 = "\
#dP2026  9 22  0  0  0.00000000       1 MIXED IGS20 FIT  COD
## 2437 172800.00000000   900.00000000 61305 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  2.0000000  1.500000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* SOURCE 1
*  2026  9 22  0  0  0.00000000
PG01 -11044.805800 -10475.672350  21929.418200    189.163300
EOF
";
    let f2 = "\
#dP2026  9 22  0  0  0.00000000       1 MIXED IGS20 FIT  GFZ
## 2437 172800.00000000   900.00000000 61305 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         5  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  2.0000000  1.500000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* SOURCE 2
*  2026  9 22  0  0  0.00000000
PG01 -11044.805800 -10475.672350  21929.418200    189.163300
EOF
";
    assert_header_records_are_60_columns(f1);
    assert_header_records_are_60_columns(f2);
    let s1 = Sp3::parse(f1.as_bytes()).expect("parse s1");
    let s2 = Sp3::parse(f2.as_bytes()).expect("parse s2");
    let (merged, _report) = merge(&[s1, s2], &MergeOptions::default()).expect("merge sources");

    assert_eq!(merged.header.data_used.as_deref(), Some("MIXED"));
    assert_eq!(merged.header.file_type.as_deref(), Some("G"));
    assert_eq!(merged.header.pos_vel_base, Some(2.0));
    assert_eq!(merged.header.clock_rate_base, Some(1.5));
}

#[test]
fn test_header_blank_vs_zero_independence() {
    // Blank descriptors and bases -> None. The `%c` file type (columns 4-5) and
    // both `%f` bases (columns 4-13 and 15-26) are blank; every other column
    // keeps its canonical content, so the blanks are what is under test.
    let blank_fixture = "\
#cP2020  6 24  0  0  0.00000000       1       IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c    cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f                          0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* BLANK TEST
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
EOF
";
    assert_header_records_are_60_columns(blank_fixture);
    let sp3_blank = Sp3::parse(blank_fixture.as_bytes()).expect("parse blank fixture");
    assert_eq!(sp3_blank.header.data_used, None);
    assert_eq!(sp3_blank.header.file_type, None);
    assert_eq!(sp3_blank.header.pos_vel_base, None);
    assert_eq!(sp3_blank.header.clock_rate_base, None);
    assert_round_trip(&sp3_blank);

    // A blank field is written back blank, in its own columns, never as a zero.
    let blank_text = sp3_blank.to_sp3_string().expect("serialize SP3 product");
    assert_header_records_are_60_columns(&blank_text);
    let l_pf = blank_text
        .lines()
        .find(|l| l.starts_with("%f"))
        .expect("%f line");
    assert_eq!(&l_pf[3..13], "          ", "blank pos/vel base columns");
    assert_eq!(
        &l_pf[14..26],
        "            ",
        "blank clock/rate base columns"
    );
    let re_blank = Sp3::parse(blank_text.as_bytes()).unwrap();
    assert_eq!(re_blank.header.data_used, None);
    assert_eq!(re_blank.header.file_type, None);
    assert_eq!(re_blank.header.pos_vel_base, None);
    assert_eq!(re_blank.header.clock_rate_base, None);

    // Explicit numeric zero bases -> Some(0.0)
    let zero_fixture = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* ZERO TEST
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
EOF
";
    assert_header_records_are_60_columns(zero_fixture);
    let sp3_zero = Sp3::parse(zero_fixture.as_bytes()).expect("parse zero fixture");
    assert_eq!(sp3_zero.header.data_used.as_deref(), Some("ORBIT"));
    assert_eq!(sp3_zero.header.file_type.as_deref(), Some("M"));
    assert_eq!(sp3_zero.header.pos_vel_base, Some(0.0));
    assert_eq!(sp3_zero.header.clock_rate_base, Some(0.0));
    assert_round_trip(&sp3_zero);

    let zero_text = sp3_zero.to_sp3_string().expect("serialize SP3 product");
    let re_zero = Sp3::parse(zero_text.as_bytes()).unwrap();
    assert_eq!(re_zero.header.pos_vel_base, Some(0.0));
    assert_eq!(re_zero.header.clock_rate_base, Some(0.0));
}

/// An explicit negative zero is a value the field states, not the absence of
/// one, and `Some(-0.0) == Some(0.0)` compares equal - so the sign is checked
/// on its own rather than through the round-trip equality above.
#[test]
fn test_header_base_negative_zero_keeps_its_sign() {
    let fixture = SP3C_FILE
        .replace(" 1.2500000", "-0.0000000")
        .replace(" 1.025000000", "-0.000000000");
    assert_header_records_are_60_columns(&fixture);
    let sp3 = Sp3::parse(fixture.as_bytes()).expect("negative zero bases parse");

    let pv = sp3.header.pos_vel_base.expect("pos/vel base present");
    let clk = sp3.header.clock_rate_base.expect("clock/rate base present");
    assert_eq!(pv, 0.0);
    assert_eq!(clk, 0.0);
    assert!(
        pv.is_sign_negative(),
        "pos/vel base keeps its negative sign"
    );
    assert!(
        clk.is_sign_negative(),
        "clock/rate base keeps its negative sign"
    );

    let text = sp3.to_sp3_string().expect("serialize SP3 product");
    let l_pf = text.lines().find(|l| l.starts_with("%f")).expect("%f line");
    assert_eq!(
        &l_pf[3..13],
        "-0.0000000",
        "negative zero is written signed"
    );
    assert_eq!(&l_pf[14..26], "-0.000000000");

    let reparsed = Sp3::parse(text.as_bytes()).expect("reparse");
    let pv = reparsed.header.pos_vel_base.expect("pos/vel base present");
    let clk = reparsed
        .header
        .clock_rate_base
        .expect("clock/rate base present");
    assert!(pv.is_sign_negative(), "written text keeps the pos/vel sign");
    assert!(
        clk.is_sign_negative(),
        "written text keeps the clock/rate sign"
    );
}

#[test]
fn test_header_base_malformed_or_non_finite_is_rejected() {
    // Malformed pos_vel_base is rejected
    let bad_pv = SP3C_FILE.replace(" 1.2500000", " INVALID_F");
    assert_parse_error_contains(&bad_pv, "pos_vel_base");

    // Non-finite pos_vel_base (NaN) is rejected
    let nan_pv = SP3C_FILE.replace(" 1.2500000", "       NaN");
    assert_parse_error_contains(&nan_pv, "pos_vel_base");

    // Non-finite clock_rate_base (infinity) is rejected
    let inf_clk = SP3C_FILE.replace(" 1.025000000", "         inf");
    assert_parse_error_contains(&inf_clk, "clock_rate_base");

    // Malformed clock_rate_base is rejected
    let bad_clk = SP3C_FILE.replace(" 1.025000000", "  BAD_CLOCK ");
    assert_parse_error_contains(&bad_clk, "clock_rate_base");
}

/// A `%f` base finer than the canonical `F10.7` / `F12.9` form still reads back
/// unambiguously from the bytes the source spent on it, so the reader keeps it.
/// The writer is what cannot restate it in those columns, and it says so.
#[test]
fn test_header_base_finer_than_canonical_field_reads_but_does_not_write() {
    let fine_pv = SP3C_FILE.replace(" 1.2500000", "1.25000001");
    assert_header_records_are_60_columns(&fine_pv);
    let sp3 = Sp3::parse(fine_pv.as_bytes()).expect("a finite value the field states must parse");
    assert_eq!(
        sp3.header.pos_vel_base,
        Some(1.25000001),
        "the reader keeps the value the source field stated"
    );
    assert_eq!(
        sp3.to_sp3_string(),
        Err(Sp3WriteError::PrecisionNotRepresentable {
            field: "pos/vel base",
            columns: 10,
            decimals: 7,
            value: 1.25000001,
        }),
        "the canonical F10.7 column cannot restate it, and the writer says so"
    );

    let fine_clk = SP3C_FILE.replace(" 1.025000000", "1.0250000001");
    assert_header_records_are_60_columns(&fine_clk);
    let sp3 = Sp3::parse(fine_clk.as_bytes()).expect("a finite value the field states must parse");
    assert_eq!(sp3.header.clock_rate_base, Some(1.0250000001));
    assert_eq!(
        sp3.to_sp3_string(),
        Err(Sp3WriteError::PrecisionNotRepresentable {
            field: "clock/rate base",
            columns: 12,
            decimals: 9,
            value: 1.0250000001,
        })
    );
}

#[test]
fn test_exact_header_column_spans() {
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    let text = sp3.to_sp3_string().expect("serialize SP3 product");
    let lines: Vec<&str> = text.lines().collect();

    // Line 1: 60 chars, cols 41..45 is "ORBIT", cols 57..60 is " TST"
    let l1 = lines[0];
    assert_eq!(l1.len(), 60, "line 1 exact width");
    assert_eq!(&l1[40..45], "ORBIT", "cols 41..45 Data Used");
    assert_eq!(&l1[46..51], "IGS14", "cols 47..51 Coordinate System");
    assert_eq!(&l1[52..55], "FIT", "cols 53..55 Orbit Type");
    assert_eq!(&l1[56..60], " TST", "cols 57..60 Agency");
    // The reserved blanks the layout puts between those labels. A label wide
    // enough to take one would read back truncated from the columns the
    // specification names, whatever this reader accepts.
    for column in [40, 46, 52, 56] {
        assert_eq!(
            &l1[column - 1..column],
            " ",
            "column {column} is reserved blank"
        );
    }

    // First %c line: 60 chars, cols 4..5 is "G ", cols 10..12 is "GPS"
    let l_pc = lines.iter().find(|l| l.starts_with("%c")).unwrap();
    assert_eq!(l_pc.len(), 60, "%c line 1 exact width");
    assert_eq!(&l_pc[3..5], "G ", "cols 4..5 File Type");
    assert_eq!(&l_pc[9..12], "GPS", "cols 10..12 Time System");

    // First %f line: 60 chars, cols 4..13 and 15..26 carry the two bases.
    let l_pf = lines.iter().find(|l| l.starts_with("%f")).unwrap();
    assert_eq!(l_pf.len(), 60, "%f line 1 exact width");
    assert_eq!(&l_pf[3..13], " 1.2500000", "cols 4..13 Pos/Vel base");
    assert_eq!(&l_pf[14..26], " 1.025000000", "cols 15..26 Clock/Rate base");
}

// --- writer refusals --------------------------------------------------------

#[test]
fn test_writer_refuses_header_text_its_columns_cannot_hold() {
    let base = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();

    let mut wide = base.clone();
    wide.header.agency = "AGENCY".to_string();
    assert_eq!(
        wide.to_sp3_string(),
        Err(Sp3WriteError::TextTooWide {
            field: "agency",
            columns: 4,
            value: "AGENCY".to_string(),
        })
    );

    let mut wide_descriptor = base.clone();
    wide_descriptor.header.data_used = Some("TOOWIDE".to_string());
    assert_eq!(
        wide_descriptor.to_sp3_string(),
        Err(Sp3WriteError::TextTooWide {
            field: "data used",
            columns: 5,
            value: "TOOWIDE".to_string(),
        })
    );

    // A line break would turn one header record into two, and the second would
    // be read as whatever its first bytes happen to look like.
    let mut injected = base.clone();
    injected.header.orbit_type = "F\nIT".to_string();
    assert_eq!(
        injected.to_sp3_string(),
        Err(Sp3WriteError::TextNotColumnSafe {
            field: "orbit type",
            value: "F\nIT".to_string(),
        })
    );

    let mut non_ascii = base.clone();
    non_ascii.comments = vec!["caf\u{e9}".to_string()];
    assert_eq!(
        non_ascii.to_sp3_string(),
        Err(Sp3WriteError::TextNotColumnSafe {
            field: "comment",
            value: "caf\u{e9}".to_string(),
        })
    );

    let mut long_comment = base;
    long_comment.comments = vec!["C".repeat(78)];
    assert_eq!(
        long_comment.to_sp3_string(),
        Err(Sp3WriteError::TextTooWide {
            field: "comment",
            columns: 77,
            value: "C".repeat(78),
        })
    );
}

/// `Sp3::parse` keeps a non-finite line-2 value so `validate_exact_sp3` can
/// report it as a typed integrity failure. It has no fixed-column form, so the
/// writer reports it rather than emitting a column that reads back as text.
#[test]
fn test_writer_refuses_non_finite_header_numbers() {
    let base = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();

    let mut nan_sow = base.clone();
    nan_sow.header.seconds_of_week = f64::NAN;
    assert_eq!(
        nan_sow.to_sp3_string(),
        Err(Sp3WriteError::NonFinite {
            field: "seconds-of-week",
        })
    );

    let mut inf_interval = base;
    inf_interval.header.epoch_interval_s = f64::INFINITY;
    assert_eq!(
        inf_interval.to_sp3_string(),
        Err(Sp3WriteError::NonFinite {
            field: "epoch interval",
        })
    );
}

#[test]
fn test_writer_refuses_values_wider_than_their_columns() {
    let base = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();

    let mut wide_week = base.clone();
    wide_week.header.gnss_week = 12_345;
    assert_eq!(
        wide_week.to_sp3_string(),
        Err(Sp3WriteError::IntegerTooWide {
            field: "GNSS week",
            columns: 4,
            value: 12_345,
        })
    );

    // A position no F14.6 column can hold would otherwise push the clock field
    // out of its own columns and re-read as a different record entirely.
    let mut far = base;
    let g01 = id(GnssSystem::Gps, 1);
    far.states[0]
        .get_mut(&g01)
        .expect("G01 has a state at the first epoch")
        .position
        .x_m = 1.0e15;
    assert_eq!(
        far.to_sp3_string(),
        Err(Sp3WriteError::RecordValueTooWide {
            field: "position x",
            sat: g01,
            epoch_index: 0,
            columns: 14,
            decimals: 6,
            column_value: 1.0e12,
        })
    );
}

#[test]
fn test_writer_refuses_a_product_whose_stored_arrays_disagree() {
    let base = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    let g01 = id(GnssSystem::Gps, 1);

    let mut short_states = base.clone();
    short_states.states.pop();
    assert_eq!(
        short_states.to_sp3_string(),
        Err(Sp3WriteError::EpochArrayLengthMismatch {
            field: "satellite states",
            epochs: 2,
            entries: 1,
        })
    );

    let mut short_codes = base.clone();
    short_codes.header.satellite_accuracy_codes.pop();
    assert_eq!(
        short_codes.to_sp3_string(),
        Err(Sp3WriteError::AccuracyCodeCountMismatch {
            satellites: 2,
            codes: 1,
        })
    );

    let mut duplicated = base.clone();
    duplicated.header.satellites.push(g01);
    duplicated.header.satellite_accuracy_codes.push(0);
    assert_eq!(
        duplicated.to_sp3_string(),
        Err(Sp3WriteError::DuplicateSatellite { sat: g01 })
    );

    // Dropping a satellite from the header would drop every record held
    // against it, silently, at every epoch.
    let mut undeclared = base.clone();
    undeclared.header.satellites.remove(0);
    undeclared.header.satellite_accuracy_codes.remove(0);
    assert_eq!(
        undeclared.to_sp3_string(),
        Err(Sp3WriteError::UndeclaredSatelliteRecord {
            sat: g01,
            epoch_index: 0,
        })
    );

    // The identifier fields are public, so a satellite that never passed the
    // constructor can reach the writer. `G00` would read back as an
    // unrepresentable token and be skipped, and `G100` spills out of its
    // three columns; neither declaration would come back, so both are refused.
    // `G99`, the top of the shared token range, is written.
    for prn in [0u8, 100, 255] {
        let bypass = GnssSatelliteId {
            system: GnssSystem::Gps,
            prn,
        };
        let mut unrepresentable = base.clone();
        unrepresentable.header.satellites.push(bypass);
        unrepresentable.header.satellite_accuracy_codes.push(0);
        assert_eq!(
            unrepresentable.to_sp3_string(),
            Err(Sp3WriteError::SatelliteNotRepresentable { sat: bypass }),
            "prn {prn}"
        );
    }
    let g99 = id(GnssSystem::Gps, 99);
    let mut top_of_range = base.clone();
    top_of_range.header.satellites.push(g99);
    top_of_range.header.satellite_accuracy_codes.push(0);
    let text = top_of_range
        .to_sp3_string()
        .expect("G99 is a representable SP3 satellite token");
    let reparsed = Sp3::parse(text.as_bytes()).expect("re-parse written SP3");
    assert!(reparsed.header.satellites.contains(&g99));
    assert_eq!(reparsed.skipped_records, 0);

    // SP3 sets no minimum epoch count and RTKLIB `readsp3` reads a file that
    // carries only a header. A product with no epoch is written with the start
    // its line-2 GPS week and seconds of week name, and reads back as itself.
    // Every per-epoch array goes with the epoch list, and the header's own
    // count goes with it too, or the product is reported as out of shape. This
    // is the shape `Sp3::parse` gives a file that carries a header and no epoch
    // records.
    let mut epochless = base;
    epochless.header.num_epochs = 0;
    epochless.epochs.clear();
    epochless.states.clear();
    epochless.clock_records.clear();
    epochless.record_accuracy_codes.clear();
    epochless.interp_raw.clear();
    epochless.epoch_j2000_s.clear();
    let text = epochless
        .to_sp3_string()
        .expect("write an epoch-less product");
    assert!(
        text.starts_with("#cP2020  6 24  0  0  0.00000000       0 "),
        "{text}"
    );
    assert!(!text.contains("\n*  "), "{text}");
    let reread = Sp3::parse(text.as_bytes()).expect("re-parse an epoch-less product");
    assert!(reread.epochs.is_empty());
    assert_eq!(reread.header.gnss_week, epochless.header.gnss_week);
    assert_eq!(
        reread.header.seconds_of_week,
        epochless.header.seconds_of_week
    );
    assert_eq!(reread.to_sp3_string().expect("rewrite"), text);
}

/// An epochless file with unreadable line-1 seconds gets its start from line 2.
/// Once the writer states that start canonically on line 1, the exact tick must
/// take precedence over the rounded large J2000-seconds `f64` on the next write.
#[test]
fn epochless_writer_preserves_exact_declared_start_tick_on_rewrite() {
    let crash_input = include_bytes!(
        "../../../../fuzz/corpus/sp3_round_trip/regression-epochless-start-tick-stability.sp3"
    );
    let parsed = Sp3::parse(crash_input).expect("fuzz input stays parseable");
    assert!(parsed.epochs.is_empty());
    assert_eq!(parsed.declared_start_j2000_s, None);
    assert_eq!(parsed.declared_start_tick, None);

    let first = parsed.to_sp3_string().expect("canonicalize MJD start");
    assert!(
        first.starts_with("#cP2020  6 24  0  0  0.00006912       0 "),
        "{first}"
    );
    let reread = Sp3::parse(first.as_bytes()).expect("parse canonical start");
    let expected_tick = (59024_i128 - 51_544) * 86_400 * 100_000_000 - 43_200 * 100_000_000 + 6_912;
    assert_eq!(reread.declared_start_tick, Some(expected_tick));
    assert_eq!(reread.to_sp3_string().expect("rewrite exact tick"), first);
}

// --- record values must restate what the product holds ----------------------

/// The value-level round trip, checked in the units the product stores: every
/// position, velocity, clock, and clock rate a file states comes back from the
/// writer's text bit for bit, not merely close.
#[test]
fn test_record_columns_restate_every_stored_value_bit_for_bit() {
    for (label, file) in [("SP3-c", SP3C_FILE), ("SP3-d", SP3D_FILE)] {
        let original = Sp3::parse(file.as_bytes()).expect("parse source SP3");
        let text = original.to_sp3_string().expect("serialize SP3 product");
        let reparsed = Sp3::parse(text.as_bytes()).expect("re-parse written SP3");

        for (idx, (states, clocks)) in reparsed
            .states
            .iter()
            .zip(&reparsed.clock_records)
            .enumerate()
        {
            for (sat, state) in states {
                let before = original.states[idx]
                    .get(sat)
                    .unwrap_or_else(|| panic!("{label}: {sat} state at epoch {idx}"));
                let written = state.position.as_array();
                let stored = before.position.as_array();
                for axis in 0..3 {
                    assert_eq!(
                        written[axis].to_bits(),
                        stored[axis].to_bits(),
                        "{label}: position bits"
                    );
                }
                assert_eq!(
                    state.clock_s.map(f64::to_bits),
                    before.clock_s.map(f64::to_bits),
                    "{label}: clock bits"
                );
                assert_eq!(
                    state.velocity.map(|v| v.as_array().map(f64::to_bits)),
                    before.velocity.map(|v| v.as_array().map(f64::to_bits)),
                    "{label}: velocity bits"
                );
                assert_eq!(
                    state.clock_rate_s_s.map(f64::to_bits),
                    before.clock_rate_s_s.map(f64::to_bits),
                    "{label}: clock rate bits"
                );
            }
            for (sat, record) in clocks {
                let before = original.clock_records[idx]
                    .get(sat)
                    .unwrap_or_else(|| panic!("{label}: {sat} clock record at epoch {idx}"));
                assert_eq!(
                    record.clock_s.to_bits(),
                    before.clock_s.to_bits(),
                    "{label}: clock-only seconds bits"
                );
                assert_eq!(
                    record.clock_us.to_bits(),
                    before.clock_us.to_bits(),
                    "{label}: clock-only retained microseconds bits"
                );
            }
        }
    }
}

/// A record value finer than the millimetre its column states is refused by
/// name, with the value the product holds in the refusal. The format's limit is
/// a reason to decline, never a licence to publish a rounded number under a
/// header that says it is the product.
#[test]
fn test_writer_refuses_a_record_value_finer_than_its_column() {
    let g01 = id(GnssSystem::Gps, 1);

    let mut fine_position = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    // Half a micrometre past the stated millimetre: an F14.6 kilometre column
    // states 15000.000000, which is a different position.
    let demanding_m = 15_000_000.000_000_5_f64;
    fine_position.states[0]
        .get_mut(&g01)
        .expect("G01 has a state at the first epoch")
        .position
        .x_m = demanding_m;
    assert_eq!(
        fine_position.to_sp3_string(),
        Err(Sp3WriteError::RecordValueNotRepresentable {
            field: "position x",
            sat: g01,
            epoch_index: 0,
            columns: 14,
            decimals: 6,
            stored: demanding_m,
            column_value: demanding_m / KM_TO_M,
        }),
        "a position the column cannot state must be reported, not rounded"
    );

    let mut fine_clock = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    // A tenth of a picosecond below the column's resolution.
    let demanding_s = 123.456_789_1e-6_f64;
    fine_clock.states[0]
        .get_mut(&g01)
        .expect("G01 has a state at the first epoch")
        .clock_s = Some(demanding_s);
    assert_eq!(
        fine_clock.to_sp3_string(),
        Err(Sp3WriteError::RecordValueNotRepresentable {
            field: "clock",
            sat: g01,
            epoch_index: 0,
            columns: 14,
            decimals: 6,
            stored: demanding_s,
            column_value: demanding_s / US_TO_S,
        })
    );
}

/// Grid inputs yield writable combined records. Deliberately finer inputs keep
/// their precision and the strict writer still identifies an unrepresentable
/// combined value by cell and field.
#[test]
fn test_grid_merge_writes_and_finer_inputs_retain_strict_writer_refusal() {
    fn source(x_km: f64) -> Sp3 {
        let file = format!(
            "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c FIXTURE
*  2020  6 24  0  0  0.00000000
PG01{x_km:14.6} -20000.000000   5000.000000    123.456789
EOF
"
        );
        Sp3::parse(file.as_bytes()).expect("parse merge source")
    }

    // One millimetre apart, so the mean sits half a millimetre off the grid.
    let (merged, _) = merge(
        &[source(15_000.000_000), source(15_000.000_001)],
        &MergeOptions {
            min_agree: 1,
            ..MergeOptions::default()
        },
    )
    .expect("merge two agreeing sources");

    let g01 = id(GnssSystem::Gps, 1);
    let text = merged.to_sp3_string().expect("grid-in merge writes");
    let reread = Sp3::parse(text.as_bytes()).expect("merged text parses");
    assert_eq!(reread.state(g01, 0), merged.state(g01, 0));

    let mut fine = source(15_000.000_000);
    fine.states[0]
        .get_mut(&g01)
        .expect("fine input G01")
        .position
        .x_m += 0.0004;
    let (merged, _) = merge(
        &[fine, source(15_000.000_001)],
        &MergeOptions {
            min_agree: 1,
            ..MergeOptions::default()
        },
    )
    .expect("merge preserves finer inputs");
    let mean_m = merged.state(g01, 0).expect("merged G01 state").position.x_m;
    assert!(
        mean_m > 15_000_000.0 && mean_m < 15_000_000.001,
        "the mean must lie strictly between the two sources: {mean_m}"
    );
    assert_eq!(
        merged.to_sp3_string(),
        Err(Sp3WriteError::RecordValueNotRepresentable {
            field: "position x",
            sat: g01,
            epoch_index: 0,
            columns: 14,
            decimals: 6,
            stored: mean_m,
            column_value: mean_m / KM_TO_M,
        }),
        "a merged mean the column cannot state must be reported by name"
    );
}

/// A signed zero is a value the format states, and the writer keeps its sign
/// through the record column.
#[test]
fn test_record_column_keeps_a_negative_zero() {
    let g01 = id(GnssSystem::Gps, 1);
    let mut sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    sp3.states[0]
        .get_mut(&g01)
        .expect("G01 has a state at the first epoch")
        .position
        .x_m = -0.0;

    let text = sp3.to_sp3_string().expect("serialize SP3 product");
    let line = text
        .lines()
        .find(|line| line.starts_with("PG01"))
        .expect("PG01 record");
    assert_eq!(&line[4..18], "     -0.000000", "the sign is written");

    let reparsed = Sp3::parse(text.as_bytes()).expect("re-parse written SP3");
    let x_m = reparsed.state(g01, 0).expect("G01 state").position.x_m;
    assert_eq!(x_m.to_bits(), (-0.0_f64).to_bits(), "the sign comes back");
}

/// The format spells some absences with a value. A stored value that would land
/// on one of them is refused: it would come back missing, which is not what the
/// product says.
#[test]
fn test_writer_refuses_values_the_format_reads_back_as_absent() {
    let g01 = id(GnssSystem::Gps, 1);

    let mut geocentre = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    {
        let state = geocentre.states[0]
            .get_mut(&g01)
            .expect("G01 has a state at the first epoch");
        state.position.x_m = 0.0;
        state.position.y_m = 0.0;
        state.position.z_m = 0.0;
    }
    assert_eq!(
        geocentre.to_sp3_string(),
        Err(Sp3WriteError::RecordReadsAsAbsent {
            field: "position",
            sat: g01,
            epoch_index: 0,
            column_value: 0.0,
        }),
        "an all-zero position is the missing-orbit sentinel, not a position"
    );

    let mut big_clock = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    // One second of clock offset is 1e6 microseconds, past the bad-clock
    // sentinel the reader treats as "no estimate".
    big_clock.states[0]
        .get_mut(&g01)
        .expect("G01 has a state at the first epoch")
        .clock_s = Some(1.0);
    assert_eq!(
        big_clock.to_sp3_string(),
        Err(Sp3WriteError::RecordReadsAsAbsent {
            field: "clock",
            sat: g01,
            epoch_index: 0,
            column_value: 1.0 / US_TO_S,
        })
    );

    let g05 = id(GnssSystem::Gps, 5);
    let mut still = Sp3::parse(SP3D_FILE.as_bytes()).unwrap();
    {
        let state = still.states[0]
            .get_mut(&g05)
            .expect("G05 has a state at the first epoch");
        let mut velocity = state.velocity.expect("SP3-d fixture carries velocities");
        velocity.vx_m_s = 0.0;
        velocity.vy_m_s = 0.0;
        velocity.vz_m_s = 0.0;
        state.velocity = Some(velocity);
    }
    assert_eq!(
        still.to_sp3_string(),
        Err(Sp3WriteError::RecordReadsAsAbsent {
            field: "velocity",
            sat: g05,
            epoch_index: 0,
            column_value: 0.0,
        }),
        "an all-zero velocity vector is the missing-velocity sentinel"
    );
}

/// A position product declares no `V` records, so a velocity or clock rate
/// stored in one has no column to be written into.
#[test]
fn test_writer_refuses_velocity_state_in_a_position_product() {
    let g01 = id(GnssSystem::Gps, 1);

    let mut with_velocity = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    with_velocity.states[0]
        .get_mut(&g01)
        .expect("G01 has a state at the first epoch")
        .velocity = Some(ItrfVelocityMS::new(1.0, 2.0, 3.0).expect("finite velocity"));
    assert_eq!(
        with_velocity.to_sp3_string(),
        Err(Sp3WriteError::VelocityStateInPositionProduct {
            field: "velocity",
            sat: g01,
            epoch_index: 0,
        })
    );

    let mut with_rate = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    with_rate.states[0]
        .get_mut(&g01)
        .expect("G01 has a state at the first epoch")
        .clock_rate_s_s = Some(1.0e-12);
    assert_eq!(
        with_rate.to_sp3_string(),
        Err(Sp3WriteError::VelocityStateInPositionProduct {
            field: "clock rate",
            sat: g01,
            epoch_index: 0,
        })
    );
}

/// One `P` record states an orbit or the missing-orbit sentinel with a clock,
/// never both, so a satellite holding a state and a clock-only record at one
/// epoch cannot be written without dropping one of them.
#[test]
fn test_writer_refuses_a_state_and_clock_record_for_one_cell() {
    let g01 = id(GnssSystem::Gps, 1);
    let mut sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    sp3.clock_records[0].insert(
        g01,
        Sp3ClockRecord {
            clock_s: 100.0 * US_TO_S,
            clock_us: 100.0,
            velocity: None,
            clock_rate_s_s: None,
            clock_rate_raw: None,
            flags: Sp3Flags::default(),
        },
    );
    assert_eq!(
        sp3.to_sp3_string(),
        Err(Sp3WriteError::ConflictingRecords {
            sat: g01,
            epoch_index: 0,
        })
    );
}

/// A clock-only record keeps the microseconds it was read from, and that is
/// what its column carries: the round trip is exact in the native unit, not
/// only in seconds.
#[test]
fn test_clock_only_record_writes_its_retained_microseconds() {
    let g02 = id(GnssSystem::Gps, 2);
    let sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    let record = sp3
        .clock_record(g02, 1)
        .expect("G02 is a clock-only record at the second epoch");
    assert_eq!(record.clock_us, 100.0);

    let text = sp3.to_sp3_string().expect("serialize SP3 product");
    let reparsed = Sp3::parse(text.as_bytes()).expect("re-parse written SP3");
    let written = reparsed
        .clock_record(g02, 1)
        .expect("the clock-only record survives the round trip");
    assert_eq!(
        written.clock_us.to_bits(),
        record.clock_us.to_bits(),
        "retained microseconds are written back unchanged"
    );
    assert_eq!(written.clock_s.to_bits(), record.clock_s.to_bits());
}

/// A retained native value with no value in the product's own units beside it
/// has no column: writing it would give the reader a rate the product does not
/// hold.
#[test]
fn test_writer_refuses_a_native_rate_with_no_stored_rate() {
    let c30 = id(GnssSystem::BeiDou, 30);
    let mut sp3 = Sp3::parse(SP3D_FILE.as_bytes()).unwrap();
    sp3.states[0].remove(&c30).expect("C30 state");
    sp3.clock_records[0].insert(
        c30,
        Sp3ClockRecord {
            clock_s: 100.0 * US_TO_S,
            clock_us: 100.0,
            velocity: None,
            clock_rate_s_s: None,
            clock_rate_raw: Some(1.0),
            flags: Sp3Flags::default(),
        },
    );
    assert_eq!(
        sp3.to_sp3_string(),
        Err(Sp3WriteError::RecordFieldsDisagree {
            field: "clock rate",
            sat: c30,
            epoch_index: 0,
            stored: None,
            native: Some(1.0),
        })
    );
}

// --- epochs and header fields the writer would otherwise derive away --------

/// The epoch records carry no time scale of their own, so an epoch tagged with
/// a scale the header does not state cannot be written as itself.
#[test]
fn test_writer_refuses_an_epoch_in_another_time_scale() {
    let mut sp3 = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    sp3.epochs[1].scale = TimeScale::Tai;
    assert_eq!(
        sp3.to_sp3_string(),
        Err(Sp3WriteError::EpochTimeScaleMismatch {
            epoch_index: 1,
            epoch_scale: TimeScale::Tai,
            header_scale: TimeScale::Gpst,
        })
    );
}

/// The day fraction an epoch is stored in, for a test that means to move one.
fn epoch_fraction(epoch: &Instant) -> f64 {
    match epoch.repr {
        InstantRepr::JulianDate(split) => split.fraction,
        InstantRepr::Nanos(_) => panic!("the SP3 parser stores epochs as split Julian dates"),
    }
}

/// Replace the day fraction of an epoch, leaving its day boundary alone.
fn set_epoch_fraction(epoch: &mut Instant, fraction: f64) {
    let InstantRepr::JulianDate(split) = &mut epoch.repr else {
        panic!("the SP3 parser stores epochs as split Julian dates");
    };
    *split = JulianDateSplit::new(split.jd_whole, fraction).expect("a finite day fraction");
}

/// Replace the whole split an epoch is stored as, boundary and residual both.
fn set_epoch_split(epoch: &mut Instant, jd_whole: f64, fraction: f64) {
    let InstantRepr::JulianDate(split) = &mut epoch.repr else {
        panic!("the SP3 parser stores epochs as split Julian dates");
    };
    *split = JulianDateSplit::new(jd_whole, fraction).expect("a finite split Julian date");
}

/// The last-place residual the tick count of a day fraction leaves behind.
///
/// This is the quantity a numerical tolerance on the epoch grid would have to
/// judge: `fraction * 86400 * 1e8` for an epoch a record states exactly is a
/// whole number only in exact arithmetic.
fn epoch_tick_residual(fraction: f64) -> f64 {
    let ticks = fraction * crate::constants::SECONDS_PER_DAY * 1.0e8;
    ticks - ticks.round()
}

/// An epoch is written only when its record restates the instant the product
/// holds. Nothing here is a tolerance, and it cannot be one: the stored
/// fraction `f64::from_bits(0.5f64.to_bits() + 1)` is nine picoseconds past
/// noon and leaves *exactly* the tick residual an ordinary parsed epoch eleven
/// seconds after J2000 leaves (see
/// `test_writer_preserves_a_parsed_epoch_whose_tick_count_is_not_whole`), yet
/// one must be refused and the other must be written. Only reading the record
/// back separates them.
#[test]
fn test_writer_refuses_an_epoch_whose_record_would_state_another_instant() {
    // The control: a fraction of exactly one half is noon, and noon is a time
    // the record states. This is what the refusal below must not sweep up.
    let mut noon = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    set_epoch_fraction(&mut noon.epochs[1], 0.5);
    let text = noon
        .to_sp3_string()
        .expect("an epoch at noon is an epoch the record states");
    assert!(
        text.contains("*  2020  6 24 12  0  0.00000000"),
        "the epoch at exactly noon is written as noon:\n{text}"
    );
    let reparsed = Sp3::parse(text.as_bytes()).expect("the written product reparses");
    assert_eq!(
        reparsed.epochs, noon.epochs,
        "a written epoch comes back as the instant it was"
    );

    // One unit in the last place above that fraction is a different instant.
    // The old grid bound put its tick residual (0.00048828125 ticks) far inside
    // a 0.06-tick slack, so the record was written as plain noon and the bit
    // was gone; the epoch it came back as was not the epoch the product held.
    let perturbed = f64::from_bits(0.5f64.to_bits() + 1);
    let mut moved = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    set_epoch_fraction(&mut moved.epochs[1], perturbed);
    let refusal = moved
        .to_sp3_string()
        .expect_err("an epoch no record states must be refused, not rounded onto one");
    let Sp3WriteError::EpochNotRestatable {
        epoch_index,
        field_seconds,
        residual_s,
    } = refusal
    else {
        panic!("expected an unrestatable-epoch refusal; got {refusal:?}");
    };
    assert_eq!(epoch_index, 1);
    assert_eq!(
        field_seconds, 0.0,
        "the record the writer declined to emit would have stated noon"
    );
    assert_eq!(
        residual_s,
        (perturbed - 0.5) * crate::constants::SECONDS_PER_DAY,
        "the refusal states the whole of the offset, 9.6 ps, not a rounded view of it"
    );
    assert!(
        residual_s > 0.0 && residual_s < 1.0e-11,
        "the epoch that was erased sat picoseconds from the record: {residual_s}"
    );

    // And the tick residual - the only quantity a numerical grid bound can see -
    // is the *same size* for this refused epoch as for an epoch that has to be
    // written. No bound on it, however tight, could have told the two apart.
    let legitimate = Sp3::parse(SP3C_FRACTIONAL_EPOCH_FILE.as_bytes()).unwrap();
    legitimate
        .to_sp3_string()
        .expect("a parsed epoch writes back");
    assert_eq!(
        epoch_tick_residual(perturbed).abs(),
        epoch_tick_residual(epoch_fraction(&legitimate.epochs[0])).abs(),
        "the refused epoch and a required one leave the same tick residual"
    );
}

/// An ordinary epoch read from a file writes back exactly, tick residual and
/// all. J2000 plus eleven seconds is the case that proves the readback did not
/// tighten anything it should not have: its fraction scales to
/// 4321099999999.9995 ticks, half a thousandth of a tick short of whole, the
/// same distance the refused epoch above sits on the other side.
#[test]
fn test_writer_preserves_a_parsed_epoch_whose_tick_count_is_not_whole() {
    let sp3 = Sp3::parse(SP3C_FRACTIONAL_EPOCH_FILE.as_bytes()).unwrap();
    assert_ne!(
        epoch_tick_residual(epoch_fraction(&sp3.epochs[0])),
        0.0,
        "this fixture is only worth anything if its tick count is not whole"
    );

    let text = sp3
        .to_sp3_string()
        .expect("every epoch the parser produces writes back");
    assert!(
        text.contains("*  2000  1  1 12  0 11.00000000"),
        "the parsed epoch is restated as the clock fields it was read from:\n{text}"
    );
    assert!(
        text.contains("*  2000  1  1 12 15 11.00000000"),
        "and so is the second one:\n{text}"
    );
    assert!(
        text.starts_with("#cP2000  1  1 12  0 11.00000000"),
        "header line 1 states the first epoch, on the same terms:\n{text}"
    );

    let reparsed = Sp3::parse(text.as_bytes()).expect("the written product reparses");
    assert_eq!(
        reparsed.epochs, sp3.epochs,
        "the epochs come back as the same split Julian dates, bit for bit"
    );
}

/// An instant a 2.x reader produced from an epoch line stays writable.
///
/// Before 3.0.0 the reader summed the clock fields in `f64` and divided by the
/// day, rounding twice; for 18:14:57.45199834 that lands one unit in the last
/// place of the fraction from the correctly rounded split the reader builds
/// now. The writer recognizes the 2.x reading of the line it would emit, as
/// the clock writer recognizes 2.x GPS-seconds exports, so a product holding
/// that instant is written with the stated line rather than refused; reading
/// the text back gives the correctly rounded split.
#[test]
fn test_writer_restates_a_2x_reading_of_a_fractional_epoch() {
    let mut sp3 = Sp3::parse(SP3C_FRACTIONAL_EPOCH_FILE.as_bytes()).unwrap();
    let fraction_2x: f64 = (18.0 * 3_600.0 + 14.0 * 60.0 + 57.451_998_34) / 86_400.0;
    let (jd_whole, fraction) = split_julian_date(2000, 1, 1, 18, 14, 57.451_998_34);
    assert_eq!(jd_whole, 2_451_544.5);
    assert_eq!(fraction.to_bits(), 0x3fe8_5517_7c9a_25f1);
    assert_eq!(fraction_2x.to_bits(), 0x3fe8_5517_7c9a_25f0);
    set_epoch_split(&mut sp3.epochs[1], jd_whole, fraction_2x);

    let text = sp3
        .to_sp3_string()
        .expect("an instant a 2.x reader built from an epoch line writes as that line");
    assert!(
        text.contains("*  2000  1  1 18 14 57.45199834\n"),
        "the 2.x reading is restated as the line it was read from:\n{text}"
    );
    let reparsed = Sp3::parse(text.as_bytes()).expect("the written product reparses");
    assert_eq!(
        reparsed.epochs[1].julian_date(),
        Some(JulianDateSplit { jd_whole, fraction }),
        "reading the line back gives the correctly rounded split"
    );
}

/// An epoch whose split does not carry its day on the `*.5` midnight boundary
/// is still an epoch a record states, and it is written.
///
/// `JulianDateSplit::new` accepts any finite `jd_whole` with a residual inside
/// one day, and `Sp3::epochs` is public, so a product can hold noon as
/// `(2451545.0, 0.0)` - the J2000 instant as the astronomy path states it - or
/// six in the evening as `(2451545.25, 0.0)`. Both land on whole ticks of the
/// record's own grid. Taking the date from `jd_whole` alone rounds each onto
/// the *following* midnight and offers a record a day off the instant, which
/// the readback then refuses: a refusal of a perfectly writable epoch rather
/// than a report of anything wrong with the product.
#[test]
fn test_writer_writes_an_epoch_held_off_the_midnight_boundary() {
    let mut sp3 = Sp3::parse(SP3C_FRACTIONAL_EPOCH_FILE.as_bytes()).unwrap();
    // 2000-01-01 12:00 and 18:00, held on a whole and on a quarter Julian day.
    set_epoch_split(&mut sp3.epochs[0], 2_451_545.0, 0.0);
    set_epoch_split(&mut sp3.epochs[1], 2_451_545.25, 0.0);

    let text = sp3
        .to_sp3_string()
        .expect("an epoch on a whole or quarter Julian day is an epoch the record states");
    assert!(
        text.contains("*  2000  1  1 12  0  0.00000000\n"),
        "Julian day 2451545.0 is noon on 2000-01-01, not midnight on the 2nd:\n{text}"
    );
    assert!(
        text.contains("*  2000  1  1 18  0  0.00000000\n"),
        "a quarter day past it is 18:00 the same day:\n{text}"
    );
    assert!(
        text.starts_with("#cP2000  1  1 12  0  0.00000000"),
        "header line 1 states the first epoch on the same terms:\n{text}"
    );

    let reparsed = Sp3::parse(text.as_bytes()).expect("the written product reparses");
    for (index, stated_jd) in [(0, 2_451_545.0), (1, 2_451_545.25)] {
        let InstantRepr::JulianDate(split) = reparsed.epochs[index].repr else {
            panic!("the SP3 parser stores epochs as split Julian dates");
        };
        assert_eq!(
            split.jd_whole + split.fraction,
            stated_jd,
            "the epoch comes back as the instant it was, on the parser's own boundary"
        );
    }
}

/// Two splits that divide one instant differently are one epoch, and the writer
/// states them as the same file - byte for byte, including the divisions that
/// put a whole day of residual on either side of the boundary.
///
/// `exact_instant` is what lets the readback see such a pair as one instant.
/// The date the candidate record states has to be derived on the same terms, or
/// the comparison would be judging a record against an instant it was never
/// offered a statement of.
#[test]
fn test_writer_states_every_division_of_one_instant_identically() {
    // The same two instants - 2000-01-01 12:00 and 18:00 - divided three ways:
    // on the whole and quarter Julian day, on the `*.5` midnight boundary the
    // parser itself builds, and with a whole day of residual either side of it.
    let divisions = [
        [(2_451_545.0, 0.0), (2_451_545.25, 0.0)],
        [(2_451_544.5, 0.5), (2_451_545.5, -0.25)],
        [(2_451_546.0, -1.0), (2_451_544.25, 1.0)],
    ];
    let written: Vec<String> = divisions
        .iter()
        .map(|division| {
            let mut sp3 = Sp3::parse(SP3C_FRACTIONAL_EPOCH_FILE.as_bytes()).unwrap();
            for (index, (jd_whole, fraction)) in division.iter().enumerate() {
                set_epoch_split(&mut sp3.epochs[index], *jd_whole, *fraction);
            }
            sp3.to_sp3_string()
                .expect("every division of a stated instant writes")
        })
        .collect();

    for text in &written[1..] {
        assert_eq!(
            text, &written[0],
            "a different division of the same two instants must write the same file"
        );
    }
    assert!(
        written[0].contains("*  2000  1  1 12  0  0.00000000\n")
            && written[0].contains("*  2000  1  1 18  0  0.00000000\n"),
        "and it is the file those two instants state:\n{}",
        written[0]
    );
}

/// A day added to every epoch on its day *boundary* is exact arithmetic, and
/// the shifted product writes and reparses unchanged. A day added through the
/// day *fraction* is not exact - it costs the fraction its low bits - and the
/// product that results holds epochs no record states. The writer says which
/// of the two it was given rather than writing both.
#[test]
fn test_writer_day_shift_is_written_when_it_is_exact_and_refused_when_it_is_not() {
    let mut next_day = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    for epoch in &mut next_day.epochs {
        let InstantRepr::JulianDate(split) = &mut epoch.repr else {
            panic!("the SP3 parser stores epochs as split Julian dates");
        };
        // `jd_whole` is an integer day number less a half; adding one to it is
        // exact at every Julian date a four-digit year can hold, and the day
        // fraction - the within-day clock - is untouched.
        *split = JulianDateSplit::new(split.jd_whole + 1.0, split.fraction).expect("shifted split");
    }
    let text = next_day
        .to_sp3_string()
        .expect("a day-shifted product whose epochs are still stated writes");
    assert!(
        text.contains("*  2020  6 25  0  0  0.00000000"),
        "the shifted epoch keeps its civil time:\n{text}"
    );
    assert!(
        text.contains("*  2020  6 25  0 15  0.00000000"),
        "including the one that is not midnight:\n{text}"
    );
    let reparsed = Sp3::parse(text.as_bytes()).expect("the written product reparses");
    assert_eq!(
        reparsed.epochs, next_day.epochs,
        "an exactly shifted epoch survives the round trip bit for bit"
    );

    // The same day, added as 86400 seconds of day fraction. The first epoch is
    // at midnight, where the carry is exact and the record still states it; the
    // second is at 00:15, where adding one to the fraction and taking it back
    // out costs seven bits and moves the epoch 6.4 picoseconds.
    let mut drifted = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    for epoch in &mut drifted.epochs {
        let InstantRepr::JulianDate(split) = &mut epoch.repr else {
            panic!("the SP3 parser stores epochs as split Julian dates");
        };
        let (jd_whole, fraction) = crate::astro::time::civil::split_julian_date_add_seconds(
            split.jd_whole,
            split.fraction,
            crate::constants::SECONDS_PER_DAY,
        );
        *split = JulianDateSplit::new(jd_whole, fraction).expect("shifted split");
    }
    let refusal = drifted
        .to_sp3_string()
        .expect_err("an epoch the shift moved off every record is refused");
    let Sp3WriteError::EpochNotRestatable {
        epoch_index,
        field_seconds,
        residual_s,
    } = refusal
    else {
        panic!("expected an unrestatable-epoch refusal; got {refusal:?}");
    };
    assert_eq!(
        epoch_index, 1,
        "the midnight epoch shifted exactly; the 00:15 one did not"
    );
    assert_eq!(field_seconds, 0.0, "00:15:00 is the record it would state");
    assert!(
        residual_s != 0.0 && residual_s.abs() < 1.0e-11,
        "the refusal measures the picoseconds the shift cost: {residual_s}"
    );
}

/// Header fields the writer forms from the body must already say what the body
/// says, or the product's own statement would be the one that is dropped.
#[test]
fn test_writer_refuses_header_fields_that_disagree_with_the_product() {
    let mut count = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    count.header.num_epochs = 7;
    assert_eq!(
        count.to_sp3_string(),
        Err(Sp3WriteError::EpochCountMismatch {
            declared: 7,
            epochs: 2,
        })
    );

    let mut scale = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    scale.header.time_scale = TimeScale::Tai;
    assert_eq!(
        scale.to_sp3_string(),
        Err(Sp3WriteError::HeaderTimeScaleMismatch {
            time_system: Sp3TimeSystem::Gps,
            time_scale: TimeScale::Tai,
        })
    );
}

/// The reader spells an absent descriptor with blank columns and trims the
/// labels it reads, so text that depends on either would not come back.
#[test]
fn test_writer_refuses_text_the_reader_would_not_return() {
    let mut blank = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    blank.header.data_used = Some(String::new());
    assert_eq!(
        blank.to_sp3_string(),
        Err(Sp3WriteError::BlankDescriptor {
            field: "data used",
            value: String::new(),
        }),
        "Some(\"\") is not the same statement as None"
    );

    let mut padded = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    padded.header.agency = " TST".to_string();
    assert_eq!(
        padded.to_sp3_string(),
        Err(Sp3WriteError::TextNotColumnStable {
            field: "agency",
            value: " TST".to_string(),
        })
    );

    let mut empty_comment = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    empty_comment.comments = vec![String::new()];
    assert_eq!(
        empty_comment.to_sp3_string(),
        Err(Sp3WriteError::EmptyComment {
            index: 0,
            value: String::new(),
        })
    );

    let mut trailing_comment = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    trailing_comment.comments = vec!["MERGED ".to_string()];
    assert_eq!(
        trailing_comment.to_sp3_string(),
        Err(Sp3WriteError::TextNotColumnStable {
            field: "comment",
            value: "MERGED ".to_string(),
        })
    );
}

/// The columns the layout reserves as blanks are not spare width for the label
/// beside them. This reader accepts a label that takes one, because it reads
/// from the separator onwards; a reader indexing the specified columns returns
/// a truncated label, so the writer declines to produce one.
#[test]
fn test_writer_refuses_labels_that_would_take_a_reserved_column() {
    let mut wide_frame = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    wide_frame.header.coordinate_system = "IGS14X".to_string();
    assert_eq!(
        wide_frame.to_sp3_string(),
        Err(Sp3WriteError::TextTooWide {
            field: "coordinate system",
            columns: 5,
            value: "IGS14X".to_string(),
        })
    );

    let mut wide_orbit = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    wide_orbit.header.orbit_type = "FITX".to_string();
    assert_eq!(
        wide_orbit.to_sp3_string(),
        Err(Sp3WriteError::TextTooWide {
            field: "orbit type",
            columns: 3,
            value: "FITX".to_string(),
        })
    );
}

/// A record field that is not a number has no written form.
#[test]
fn test_writer_refuses_a_record_value_with_no_written_form() {
    let g01 = id(GnssSystem::Gps, 1);

    let mut not_a_number = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    not_a_number.states[0]
        .get_mut(&g01)
        .expect("G01 has a state at the first epoch")
        .position
        .y_m = f64::NAN;
    assert_eq!(
        not_a_number.to_sp3_string(),
        Err(Sp3WriteError::RecordValueNonFinite {
            field: "position y",
            sat: g01,
            epoch_index: 0,
        })
    );
}

/// The same product with every epoch held as integer nanoseconds from the
/// J2000 origin, the count each parsed epoch's exact whole-second axis names.
fn with_nanosecond_epochs(product: &Sp3) -> Sp3 {
    let mut counted = product.clone();
    for (epoch, seconds) in counted.epochs.iter_mut().zip(&product.epoch_j2000_s) {
        assert_eq!(seconds.fract(), 0.0, "fixture epochs are whole seconds");
        epoch.repr = InstantRepr::Nanos(*seconds as i128 * 1_000_000_000);
    }
    counted
}

/// An epoch held as integer nanoseconds is read from the J2000 origin in its own
/// scale and written as the record that count names - the record the parser
/// read the equivalent split Julian date from, byte for byte. That includes an
/// epoch eleven seconds after J2000, whose day fraction is not a dyadic
/// rational and whose split the parser builds only approximately.
#[test]
fn test_writer_states_nanosecond_epochs_from_the_j2000_origin() {
    for text in [SP3C_FILE, SP3C_FRACTIONAL_EPOCH_FILE] {
        let parsed = Sp3::parse(text.as_bytes()).unwrap();
        let counted = with_nanosecond_epochs(&parsed);
        let from_splits = parsed.to_sp3_string().expect("write split epochs");
        let from_counts = counted.to_sp3_string().expect("write nanosecond epochs");
        assert_eq!(from_counts, from_splits);

        // Writers mirror readers: the written records read back as the parser's
        // own epochs, and the count and the split sit on one J2000 axis.
        let reread = Sp3::parse(from_counts.as_bytes()).unwrap();
        assert_eq!(reread.epochs, parsed.epochs);
        assert_eq!(reread.epochs_j2000_seconds(), parsed.epochs_j2000_seconds());
        for (index, count) in counted.epochs.iter().enumerate() {
            assert_eq!(
                super::interp::instant_to_j2000_seconds(count),
                Some(parsed.epoch_j2000_s[index])
            );
        }
    }
}

/// The count's calendar decomposition is exact integer arithmetic on both sides
/// of the origin: ten nanoseconds before J2000 is the last tick of the
/// preceding second, and a count a whole number of days before it lands on
/// the same clock time of an earlier day.
#[test]
fn test_writer_decomposes_nanosecond_epochs_before_the_origin() {
    let mut counted = with_nanosecond_epochs(&Sp3::parse(SP3C_FILE.as_bytes()).unwrap());
    counted.epochs[0].repr = InstantRepr::Nanos(-10);
    counted.epochs[1].repr = InstantRepr::Nanos(-86_400 * 1_000_000_000);
    let text = counted.to_sp3_string().expect("write nanosecond epochs");
    let epoch_lines: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("*  "))
        .collect();
    assert_eq!(
        epoch_lines,
        vec![
            "*  2000  1  1 11 59 59.99999999",
            "*  1999 12 31 12  0  0.00000000"
        ]
    );
    assert!(text.starts_with("#cP2000  1  1 11 59 59.99999999"));
}

/// A count the seconds field cannot state - finer than its 10-nanosecond tick,
/// or past the four-digit year - is refused by name, never rounded onto a
/// neighbouring record.
#[test]
fn test_writer_refuses_nanosecond_epochs_no_record_states() {
    let parsed = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();

    let mut off_tick = with_nanosecond_epochs(&parsed);
    let InstantRepr::Nanos(count) = off_tick.epochs[1].repr else {
        unreachable!("set to a count above")
    };
    off_tick.epochs[1].repr = InstantRepr::Nanos(count + 5);
    assert_eq!(
        off_tick.to_sp3_string(),
        Err(Sp3WriteError::EpochNotRestatable {
            epoch_index: 1,
            field_seconds: 0.0,
            residual_s: 5.0 / 1.0e9,
        })
    );

    let mut far = with_nanosecond_epochs(&parsed);
    far.epochs[1].repr = InstantRepr::Nanos(i128::MAX);
    assert!(matches!(
        far.to_sp3_string(),
        Err(Sp3WriteError::YearNotRepresentable { epoch_index: 1, .. })
    ));
}

/// A count with a sub-second part that is a whole number of ticks is written
/// as the record that states it, reads back to a split Julian date on the same
/// tick, and that split writes the same bytes again.
#[test]
fn test_writer_restates_sub_second_nanosecond_epochs() {
    let parsed = Sp3::parse(SP3C_FILE.as_bytes()).unwrap();
    let mut counted = with_nanosecond_epochs(&parsed);
    for epoch in &mut counted.epochs {
        let InstantRepr::Nanos(count) = epoch.repr else {
            unreachable!("set to a count above")
        };
        epoch.repr = InstantRepr::Nanos(count + 123_456_780);
    }
    let text = counted.to_sp3_string().expect("write sub-second counts");
    assert!(text.contains("*  2020  6 24  0  0  0.12345678\n"), "{text}");
    assert!(text.contains("*  2020  6 24  0 15  0.12345678\n"), "{text}");

    let reread = Sp3::parse(text.as_bytes()).unwrap();
    let expected: Vec<Option<i128>> = counted
        .epochs
        .iter()
        .map(|epoch| match epoch.repr {
            InstantRepr::Nanos(count) => Some(count / 10),
            InstantRepr::JulianDate(_) => None,
        })
        .collect();
    assert_eq!(super::grid::product_ticks(&reread), expected);
    assert_eq!(super::grid::product_ticks(&counted), expected);
    assert_eq!(reread.to_sp3_string().expect("rewrite"), text);
}

/// Interpolation reads a count on the axis a split Julian date sits on: the
/// same product with every epoch held as a count interpolates bit for bit as
/// the parsed product, and a query held as a count equals the same query in
/// seconds.
#[test]
fn nanosecond_epochs_interpolate_on_the_split_axis() {
    let parsed = grg_final_product();
    let counted = with_nanosecond_epochs(&parsed);
    let sat = parsed.satellites()[0];
    let start = parsed.epoch_j2000_s[0];
    for offset_s in [450.0, 3_600.0, 40_050.0] {
        let query_s = start + offset_s;
        let expected = parsed
            .position_at_j2000_seconds(sat, query_s)
            .expect("parsed product serves the query");
        let from_counts = counted
            .position(
                sat,
                Instant::from_nanos(parsed.header.time_scale, query_s as i128 * 1_000_000_000),
            )
            .expect("counted product serves the query");
        assert_eq!(from_counts.position, expected.position, "{offset_s}");
        assert_eq!(from_counts.clock_s, expected.clock_s, "{offset_s}");
    }
}

/// The node axis is one axis: an instant a nanosecond short of a whole second
/// lands on that second whether it is held as a split Julian date or as a
/// count, and one a microsecond short keeps its place, both ways.
#[test]
fn node_axis_agrees_for_split_and_count_near_a_whole_second() {
    use super::interp::precise_node_j2000_seconds_from_instant;
    let whole_s: i128 = 646_272_000;
    for below_ns in [1_i128, 1_000] {
        let count = whole_s * 1_000_000_000 - below_ns;
        let from_count =
            precise_node_j2000_seconds_from_instant(&Instant::from_nanos(TimeScale::Gpst, count))
                .unwrap();
        let days = count.div_euclid(86_400_000_000_000);
        let within_ns = count.rem_euclid(86_400_000_000_000);
        let split = Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(
                crate::constants::J2000_JD + days as f64,
                within_ns as f64 / 86_400_000_000_000.0,
            )
            .unwrap(),
        );
        let from_split = precise_node_j2000_seconds_from_instant(&split).unwrap();
        assert_eq!(from_count, from_split, "{below_ns} ns below");
        let expected = if below_ns == 1 {
            whole_s as f64
        } else {
            (whole_s - 1) as f64 + 0.999_999
        };
        assert_eq!(from_count, expected, "{below_ns} ns below");
    }
}

#[test]
fn sp3_rtklib_handles_large_cancelling_julian_date_split_without_hanging() {
    let parsed = grg_final_product();
    let sat = parsed.satellites()[0];

    let cancelling_out_of_range = Instant::from_julian_date(
        parsed.header.time_scale,
        JulianDateSplit {
            jd_whole: 1.0e24,
            fraction: -1.0e24,
        },
    );
    assert!(matches!(
        parsed.position(sat, cancelling_out_of_range),
        Err(Error::EpochOutOfRange)
    ));

    // Cancelling split representing an exact interior product epoch (fraction 0.0
    // or 0.5, exact at 1e14 ULP = 2^-6) matches its canonical query bit for bit.
    let (target, target_split) = parsed.epochs[1..parsed.epochs.len() - 1]
        .iter()
        .find_map(|&epoch| match epoch.repr {
            InstantRepr::JulianDate(split) if split.fraction == 0.0 || split.fraction == 0.5 => {
                Some((epoch, split))
            }
            _ => None,
        })
        .expect("interior exact half-day epoch in parsed SP3");
    let big = 1.0e14_f64;
    let cancelling_in_range = Instant::from_julian_date(
        parsed.header.time_scale,
        JulianDateSplit {
            jd_whole: big,
            fraction: (target_split.jd_whole - big) + target_split.fraction,
        },
    );
    let expected = parsed.position(sat, target).expect("canonical SP3 query");
    let got = parsed
        .position(sat, cancelling_in_range)
        .expect("cancelling SP3 query");
    assert_eq!(got.position.x_m.to_bits(), expected.position.x_m.to_bits());
    assert_eq!(got.position.y_m.to_bits(), expected.position.y_m.to_bits());
    assert_eq!(got.position.z_m.to_bits(), expected.position.z_m.to_bits());
    assert_eq!(
        got.clock_s.map(f64::to_bits),
        expected.clock_s.map(f64::to_bits)
    );
}
