use std::fs;
use std::mem;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use sidereon_core::ephemeris::{
    precise_interpolant_store_checksum64, MmapPreciseEphemerisInterpolant,
    PreciseEphemerisInterpolant, PreciseEphemerisSamples, PreciseInterpolantStoreError, Sp3,
    Sp3InterpolationOptions,
};
use sidereon_core::{Error, GnssSatelliteId, GnssSystem};

const COD_5M_FIXTURE: &str = "tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3";
/// 15-minute product with the G01 records from 07:30 through 10:00 GPST
/// removed, so its 07:15 and 10:15 nodes bracket a three-hour hole.
const GAP_15M_FIXTURE: &str = "tests/fixtures/sp3/GAP_G01_20201760000_15M.sp3";

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(name)
}

fn temp_path(name: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time after epoch")
        .as_nanos();
    std::env::temp_dir().join(format!("{name}-{}-{nonce}", std::process::id()))
}

fn fixture_sp3() -> Sp3 {
    let bytes = fs::read(fixture_path(COD_5M_FIXTURE)).expect("read SP3 fixture");
    Sp3::parse(&bytes).expect("parse SP3 fixture")
}

fn gps(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS satellite")
}

fn assert_state_bits_eq(
    sat: GnssSatelliteId,
    epoch_j2000_s: f64,
    mapped: sidereon_core::ephemeris::Sp3State,
    memory: sidereon_core::ephemeris::Sp3State,
) {
    assert_eq!(
        mapped.position.as_array().map(f64::to_bits),
        memory.position.as_array().map(f64::to_bits),
        "{sat} position bits differ at {epoch_j2000_s}"
    );
    assert_eq!(
        mapped.clock_s.map(f64::to_bits),
        memory.clock_s.map(f64::to_bits),
        "{sat} clock bits differ at {epoch_j2000_s}"
    );
}

#[test]
fn precise_interpolant_store_build_is_deterministic_for_same_product() {
    let sp3 = fixture_sp3();
    let first = PreciseEphemerisInterpolant::from_sp3(&sp3)
        .to_mmap_store_bytes()
        .expect("first artifact build");
    let second = PreciseEphemerisInterpolant::from_sp3(&sp3)
        .to_mmap_store_bytes()
        .expect("second artifact build");

    assert_eq!(first, second);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_bytes(&first).expect("artifact opens from bytes");
    assert_eq!(mapped.as_bytes().as_ptr(), first.as_ptr());
    assert_eq!(
        mapped.checksum64(),
        precise_interpolant_store_checksum64(&first)
    );
    assert_eq!(mapped.as_bytes(), first.as_slice());
}

#[test]
fn mapped_precise_interpolant_matches_in_memory_bits_at_records_and_midpoints() {
    let sp3 = fixture_sp3();
    let memory = PreciseEphemerisInterpolant::from_sp3(&sp3);
    let bytes = memory
        .to_mmap_store_bytes()
        .expect("build precise interpolant artifact");
    let store_path = temp_path("precise-interpolant-store").with_extension("bin");
    fs::write(&store_path, &bytes).expect("write artifact");

    {
        let mapped =
            MmapPreciseEphemerisInterpolant::from_path(&store_path).expect("read artifact");
        assert_eq!(mapped.time_scale(), memory.time_scale());
        assert_eq!(&mapped.satellites()[..3], &[gps(1), gps(2), gps(3)]);

        let epochs = sp3.epochs_j2000_seconds();
        let mut queries = Vec::new();
        queries.extend(epochs.iter().take(24).copied());
        queries.extend(
            epochs
                .windows(2)
                .take(24)
                .map(|window| 0.5 * (window[0] + window[1])),
        );

        for sat in [gps(1), gps(2), gps(3)] {
            for &epoch_j2000_s in &queries {
                let parsed = sp3
                    .position_at_j2000_seconds(sat, epoch_j2000_s)
                    .expect("parsed SP3 evaluation");
                let got = mapped
                    .position_at_j2000_seconds(sat, epoch_j2000_s)
                    .expect("mapped evaluation");
                let want = memory
                    .position_at_j2000_seconds(sat, epoch_j2000_s)
                    .expect("in-memory evaluation");
                assert_state_bits_eq(sat, epoch_j2000_s, want, parsed);
                assert_state_bits_eq(sat, epoch_j2000_s, got, want);
            }
        }
    }

    fs::remove_file(store_path).expect("remove temp artifact");
}

/// The mapped reader carries its own copy of the coverage-gap policy (query
/// gate plus contiguous-run bracket) over the byte-indexed node axis. Pin it to
/// the in-memory interpolant on the gapped fixture: bit-identical states where
/// both evaluate, and the same rejection at the edges and inside the hole.
#[test]
fn mapped_precise_interpolant_matches_in_memory_across_a_coverage_gap() {
    let bytes = fs::read(fixture_path(GAP_15M_FIXTURE)).expect("read gapped SP3 fixture");
    let sp3 = Sp3::parse(&bytes).expect("parse gapped SP3 fixture");
    let memory = PreciseEphemerisInterpolant::from_sp3(&sp3);
    let mapped = MmapPreciseEphemerisInterpolant::from_vec(
        memory
            .to_mmap_store_bytes()
            .expect("build precise interpolant artifact"),
    )
    .expect("read artifact");

    let epochs = sp3.epochs_j2000_seconds();
    let nominal_s = 900.0;
    let first = epochs[0];
    let last = epochs[epochs.len() - 1];
    // The G01 hole is bracketed by its 07:15 and 10:15 nodes; every other
    // satellite is contiguous across the whole day.
    let hole_lo = 646_254_900.0;
    let hole_hi = 646_265_700.0;

    let mut queries: Vec<f64> = epochs.clone();
    queries.extend(epochs.windows(2).map(|w| 0.5 * (w[0] + w[1])));
    // One nominal spacing past either edge is admitted; beyond it is refused.
    let edge_overreach = [first - nominal_s - 50.0, last + nominal_s + 50.0];
    queries.extend([first - nominal_s, last + nominal_s]);
    queries.extend(edge_overreach);
    // The admitted margins on either side of the hole, and in-gap points that
    // must be refused for G01 alone.
    let hole_margins = [hole_lo + nominal_s, hole_hi - nominal_s];
    let in_hole = [
        hole_lo + nominal_s + 1.0,
        646_260_300.0,
        hole_hi - nominal_s - 1.0,
    ];
    queries.extend(hole_margins);
    queries.extend(in_hole);

    for sat in [gps(1), gps(2)] {
        for &epoch_j2000_s in &queries {
            let parsed = sp3.position_at_j2000_seconds(sat, epoch_j2000_s);
            let got = mapped.position_at_j2000_seconds(sat, epoch_j2000_s);
            let want = memory.position_at_j2000_seconds(sat, epoch_j2000_s);
            for (label, other) in [("cached", &want), ("mapped", &got)] {
                match (&parsed, other) {
                    (Ok(p), Ok(o)) => assert_state_bits_eq(sat, epoch_j2000_s, *o, *p),
                    (Err(p), Err(o)) => {
                        assert_eq!(o, p, "{sat} at {epoch_j2000_s}: {label} rejection differs");
                    }
                    (p, o) => {
                        panic!("{sat} at {epoch_j2000_s}: parsed {p:?} vs {label} {o:?}")
                    }
                }
            }
        }

        // The rejection path was exercised, not vacuously matched.
        for epoch_j2000_s in edge_overreach {
            assert!(
                mapped
                    .position_at_j2000_seconds(sat, epoch_j2000_s)
                    .is_err(),
                "{sat} at {epoch_j2000_s}: edge over-reach must be refused"
            );
        }
    }
    for epoch_j2000_s in hole_margins {
        mapped
            .position_at_j2000_seconds(gps(1), epoch_j2000_s)
            .unwrap_or_else(|e| panic!("G01 hole margin {epoch_j2000_s} must evaluate: {e:?}"));
    }
    for epoch_j2000_s in in_hole {
        assert!(
            mapped
                .position_at_j2000_seconds(gps(1), epoch_j2000_s)
                .is_err(),
            "G01 in-hole query {epoch_j2000_s} must be refused"
        );
        mapped
            .position_at_j2000_seconds(gps(2), epoch_j2000_s)
            .unwrap_or_else(|e| panic!("G02 has no hole at {epoch_j2000_s}: {e:?}"));
    }
}

#[test]
fn borrowed_precise_interpolant_store_rejects_unaligned_zero_copy_slice() {
    let sp3 = fixture_sp3();
    let bytes = sp3
        .precise_interpolant_store_bytes()
        .expect("build precise interpolant artifact");
    let mut padded = vec![0u8; bytes.len() + mem::align_of::<f64>()];

    for offset in 0..mem::align_of::<f64>() {
        padded[offset..offset + bytes.len()].copy_from_slice(&bytes);
        let candidate = &padded[offset..offset + bytes.len()];
        if (candidate.as_ptr() as usize).is_multiple_of(mem::align_of::<f64>()) {
            continue;
        }
        let err = MmapPreciseEphemerisInterpolant::from_bytes(candidate)
            .expect_err("unaligned borrowed artifact must fail");
        assert!(matches!(err, PreciseInterpolantStoreError::Parse { .. }));
        return;
    }

    panic!("test allocator did not provide any unaligned candidate slice");
}

#[test]
fn precise_interpolant_store_rejects_corrupt_and_truncated_artifacts() {
    let sp3 = fixture_sp3();
    let bytes = sp3
        .precise_interpolant_store_bytes()
        .expect("build precise interpolant artifact");

    let mut corrupt = bytes.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x80;
    let err = MmapPreciseEphemerisInterpolant::from_bytes(&corrupt)
        .expect_err("corrupt artifact must fail");
    assert!(matches!(err, PreciseInterpolantStoreError::Checksum { .. }));

    // A short store is truncated, with both lengths, not a checksum mismatch.
    let truncated = &bytes[..bytes.len() - 1];
    let err = MmapPreciseEphemerisInterpolant::from_bytes(truncated)
        .expect_err("truncated artifact must fail");
    assert_eq!(
        err,
        PreciseInterpolantStoreError::Truncated {
            declared: bytes.len() as u64,
            available: bytes.len() as u64 - 1,
        }
    );
}

fn header_checksum(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(
        bytes[HEADER_CHECKSUM_OFFSET..HEADER_CHECKSUM_OFFSET + 8]
            .try_into()
            .unwrap(),
    )
}

const HEADER_VERSION_OFFSET: usize = 8;
const HEADER_SAT_COUNT_OFFSET: usize = 12;
const HEADER_INDEX_OFFSET_OFFSET: usize = 16;
const HEADER_DATA_OFFSET_OFFSET: usize = 24;
const HEADER_TOTAL_LEN_OFFSET: usize = 32;
const V1_STORE_VERSION: u16 = 1;
const V2_STORE_VERSION: u16 = 2;
const V3_STORE_VERSION: u16 = 3;
const SAT_INDEX_RECORD_LEN: usize = 96;
const SAT_POSITION_COUNT_OFFSET: usize = 4;
const SAT_CLOCK_NODE_COUNT_OFFSET: usize = 8;
const SAT_CLOCK_ARC_COUNT_OFFSET: usize = 12;
const SAT_POS_X_OFFSET: usize = 16;
const SAT_POS_KX_OFFSET: usize = 24;
const SAT_POS_KY_OFFSET: usize = 32;
const SAT_POS_KZ_OFFSET: usize = 40;
const SAT_CLOCK_NODE_OFFSET: usize = 48;
const SAT_CLOCK_ARC_OFFSET: usize = 56;
const SAT_CHECKSUM_OFFSET: usize = 80;
const CLOCK_ARC_RECORD_LEN: usize = 64;
const CLOCK_ARC_ARRAY_OFFSETS: [usize; 5] = [8, 16, 24, 32, 40];
const ACCURACY_VALUE_RECORD_LEN: usize = 16;
const STORE_ALIGNMENT: usize = 4096;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn read_u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn read_u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

fn read_u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn write_u16_at(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn write_u64_at(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(FNV_PRIME)
    })
}

fn legacy_v1_checksum64(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .enumerate()
        .fold(FNV_OFFSET_BASIS, |hash, (index, byte)| {
            let value = if (HEADER_CHECKSUM_OFFSET..HEADER_CHECKSUM_OFFSET + 8).contains(&index) {
                0
            } else {
                *byte
            };
            (hash ^ u64::from(value)).wrapping_mul(FNV_PRIME)
        })
}

fn align_store_offset(offset: usize) -> usize {
    (offset + STORE_ALIGNMENT - 1) & !(STORE_ALIGNMENT - 1)
}

fn project_v2_store_to_v1(bytes: &[u8]) -> Vec<u8> {
    assert_eq!(read_u16_at(bytes, HEADER_VERSION_OFFSET), V2_STORE_VERSION);

    let satellite_count = read_u32_at(bytes, HEADER_SAT_COUNT_OFFSET) as usize;
    let index_offset = read_u64_at(bytes, HEADER_INDEX_OFFSET_OFFSET) as usize;
    let data_offset = read_u64_at(bytes, HEADER_DATA_OFFSET_OFFSET) as usize;
    let mut legacy = bytes[..data_offset].to_vec();

    for satellite_index in 0..satellite_count {
        let record_offset = index_offset + satellite_index * SAT_INDEX_RECORD_LEN;
        let original_record = &bytes[record_offset..record_offset + SAT_INDEX_RECORD_LEN];
        let position_count = read_u32_at(original_record, SAT_POSITION_COUNT_OFFSET) as usize;
        let clock_node_count = read_u32_at(original_record, SAT_CLOCK_NODE_COUNT_OFFSET) as usize;
        let clock_arc_count = read_u32_at(original_record, SAT_CLOCK_ARC_COUNT_OFFSET) as usize;
        let original_data_offset = read_u64_at(original_record, SAT_DATA_OFFSET_OFFSET) as usize;
        let original_data_len = read_u64_at(original_record, SAT_DATA_LEN_OFFSET) as usize;
        let original_data_end = original_data_offset + original_data_len;
        let original_accuracy_start =
            read_u64_at(original_record, SAT_POS_KZ_OFFSET) as usize + position_count * 8;
        let accuracy_record_count = position_count * 3 + clock_node_count;
        let removed_accuracy_len = accuracy_record_count * ACCURACY_VALUE_RECORD_LEN;
        let original_accuracy_end = original_accuracy_start + removed_accuracy_len;
        assert!(original_accuracy_start >= original_data_offset);
        assert!(original_accuracy_end <= original_data_end);

        let new_data_offset = align_store_offset(legacy.len());
        legacy.resize(new_data_offset, 0);
        legacy.extend_from_slice(&bytes[original_data_offset..original_accuracy_start]);
        legacy.extend_from_slice(&bytes[original_accuracy_end..original_data_end]);
        let new_data_len = original_data_len - removed_accuracy_len;

        let relocate_offset = |original_offset: usize| {
            assert!(
                original_offset < original_accuracy_start
                    || original_offset >= original_accuracy_end
            );
            let original_relative = original_offset - original_data_offset;
            let new_relative = if original_offset < original_accuracy_start {
                original_relative
            } else {
                original_relative - removed_accuracy_len
            };
            new_data_offset + new_relative
        };

        let mut relocated_offsets = Vec::with_capacity(6);
        for field_offset in [
            SAT_POS_X_OFFSET,
            SAT_POS_KX_OFFSET,
            SAT_POS_KY_OFFSET,
            SAT_POS_KZ_OFFSET,
            SAT_CLOCK_NODE_OFFSET,
            SAT_CLOCK_ARC_OFFSET,
        ] {
            relocated_offsets.push((
                field_offset,
                relocate_offset(read_u64_at(original_record, field_offset) as usize),
            ));
        }
        for (field_offset, relocated_offset) in relocated_offsets {
            write_u64_at(
                &mut legacy,
                record_offset + field_offset,
                relocated_offset as u64,
            );
        }
        write_u64_at(
            &mut legacy,
            record_offset + SAT_DATA_OFFSET_OFFSET,
            new_data_offset as u64,
        );
        write_u64_at(
            &mut legacy,
            record_offset + SAT_DATA_LEN_OFFSET,
            new_data_len as u64,
        );

        let original_arc_offset = read_u64_at(original_record, SAT_CLOCK_ARC_OFFSET) as usize;
        for arc_index in 0..clock_arc_count {
            let original_arc_record = original_arc_offset + arc_index * CLOCK_ARC_RECORD_LEN;
            let relocated_arc_record = relocate_offset(original_arc_record);
            for field_offset in CLOCK_ARC_ARRAY_OFFSETS {
                let original_array_offset =
                    read_u64_at(bytes, original_arc_record + field_offset) as usize;
                write_u64_at(
                    &mut legacy,
                    relocated_arc_record + field_offset,
                    relocate_offset(original_array_offset) as u64,
                );
            }
        }

        let payload_checksum = fnv1a64(&legacy[new_data_offset..new_data_offset + new_data_len]);
        write_u64_at(
            &mut legacy,
            record_offset + SAT_CHECKSUM_OFFSET,
            payload_checksum,
        );
    }

    write_u16_at(&mut legacy, HEADER_VERSION_OFFSET, V1_STORE_VERSION);
    let legacy_total_len = legacy.len() as u64;
    write_u64_at(&mut legacy, HEADER_TOTAL_LEN_OFFSET, legacy_total_len);
    write_u64_at(&mut legacy, HEADER_CHECKSUM_OFFSET, 0);
    let checksum = legacy_v1_checksum64(&legacy);
    write_u64_at(&mut legacy, HEADER_CHECKSUM_OFFSET, checksum);
    legacy
}

/// Open `bytes` on the verified path and on the attested path, the attested
/// claim being the checksum the header declares.
fn open_both_ways(
    bytes: &[u8],
) -> [Result<MmapPreciseEphemerisInterpolant<'static>, PreciseInterpolantStoreError>; 2] {
    let claimed = if bytes.len() >= HEADER_CHECKSUM_OFFSET + 8 {
        header_checksum(bytes)
    } else {
        0
    };
    [
        MmapPreciseEphemerisInterpolant::from_vec(bytes.to_vec()),
        MmapPreciseEphemerisInterpolant::from_vec_attested(bytes.to_vec(), claimed),
    ]
}

#[test]
fn precise_interpolant_store_reports_framing_by_cause_on_both_paths() {
    let bytes = fixture_sp3()
        .precise_interpolant_store_bytes()
        .expect("build precise interpolant artifact");
    let len = bytes.len() as u64;

    for cut in [bytes.len() - 1, bytes.len() - 4096, STORE_HEADER_LEN] {
        for result in open_both_ways(&bytes[..cut]) {
            assert_eq!(
                result.err(),
                Some(PreciseInterpolantStoreError::Truncated {
                    declared: len,
                    available: cut as u64,
                }),
                "cut at {cut}"
            );
        }
    }
    for cut in [0, 7, 8, 40, STORE_HEADER_LEN - 1] {
        for result in open_both_ways(&bytes[..cut]) {
            assert_eq!(
                result.err(),
                Some(PreciseInterpolantStoreError::HeaderTruncated {
                    available: cut as u64,
                }),
                "cut at {cut}"
            );
        }
    }

    let mut longer = bytes.clone();
    longer.push(0);
    for result in open_both_ways(&longer) {
        assert_eq!(
            result.err(),
            Some(PreciseInterpolantStoreError::TrailingBytes {
                declared: len,
                available: len + 1,
            })
        );
    }

    let mut foreign = bytes.clone();
    foreign[..8].copy_from_slice(b"NOTASTOR");
    for result in open_both_ways(&foreign) {
        assert_eq!(
            result.err(),
            Some(PreciseInterpolantStoreError::BadMagic {
                found: *b"NOTASTOR"
            })
        );
    }
}

#[test]
fn precise_interpolant_store_reports_a_corrupt_span_by_cause_on_both_paths() {
    let bytes = fixture_sp3()
        .precise_interpolant_store_bytes()
        .expect("build precise interpolant artifact");
    let first_sat = MmapPreciseEphemerisInterpolant::from_vec(bytes.clone())
        .expect("pristine store opens")
        .satellites()[0];

    // The first index record's payload length, grown past the store. The
    // store keeps its length, so this is corruption, not truncation.
    let data_offset_at = STORE_HEADER_LEN + SAT_DATA_OFFSET_OFFSET;
    let data_len_at = STORE_HEADER_LEN + SAT_DATA_LEN_OFFSET;
    let data_offset = u64::from_le_bytes(
        bytes[data_offset_at..data_offset_at + 8]
            .try_into()
            .unwrap(),
    );
    let mut corrupt = bytes.clone();
    corrupt[data_len_at..data_len_at + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());

    let [verified, attested] = open_both_ways(&corrupt);
    assert!(
        matches!(
            verified.err(),
            Some(PreciseInterpolantStoreError::Checksum { .. })
        ),
        "the verified path hashes the store first"
    );
    assert_eq!(
        attested.err(),
        Some(PreciseInterpolantStoreError::RangeOutOfBounds {
            region: "satellite data",
            sat: Some(first_sat),
            offset: data_offset,
            len: 1 << 40,
            available: bytes.len() as u64,
        })
    );

    // A payload byte flipped in place keeps every length: the verified path
    // names the checksum.
    let mut flipped = bytes.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0x80;
    let [verified, _] = open_both_ways(&flipped);
    assert!(matches!(
        verified.err(),
        Some(PreciseInterpolantStoreError::Checksum { .. })
    ));
}

/// Midpoint of the G01 hole, bracketed by the 07:15 and 10:15 nodes.
const GAP_MID_HOLE_J2000_S: f64 = 646_260_300.0;
/// Header bytes 48..56 hold the gap threshold factor, all-zero for the default.
const HEADER_GAP_THRESHOLD_FACTOR_OFFSET: usize = 48;
const HEADER_CHECKSUM_OFFSET: usize = 40;
const STORE_HEADER_LEN: usize = 64;
/// Byte offsets of a satellite's payload offset and length in its 96-byte
/// index record.
const SAT_DATA_OFFSET_OFFSET: usize = 64;
const SAT_DATA_LEN_OFFSET: usize = 72;

fn gapped_sp3() -> Sp3 {
    let bytes = fs::read(fixture_path(GAP_15M_FIXTURE)).expect("read gapped SP3 fixture");
    Sp3::parse(&bytes).expect("parse gapped SP3 fixture")
}

#[test]
fn precise_interpolant_store_carries_a_non_default_gap_threshold() {
    let default_bytes = PreciseEphemerisInterpolant::from_sp3(&gapped_sp3())
        .to_mmap_store_bytes()
        .expect("default artifact");
    // V2 encodes the default gap policy with a zero-valued header field.
    assert!(
        default_bytes[HEADER_GAP_THRESHOLD_FACTOR_OFFSET..STORE_HEADER_LEN]
            .iter()
            .all(|&b| b == 0)
    );
    let default_mapped = MmapPreciseEphemerisInterpolant::from_vec(default_bytes).expect("open");
    assert_eq!(
        default_mapped.interpolation_options(),
        Sp3InterpolationOptions::default()
    );
    assert!(default_mapped
        .position_at_j2000_seconds(gps(1), GAP_MID_HOLE_J2000_S)
        .is_err());

    // The hole is twelve nominal spacings wide; 13 bridges it.
    let wide = Sp3InterpolationOptions::new(13.0).expect("valid policy");
    let memory =
        PreciseEphemerisInterpolant::from_sp3(&gapped_sp3().with_interpolation_options(wide));
    let wide_bytes = memory.to_mmap_store_bytes().expect("wide artifact");
    assert_eq!(
        f64::from_le_bytes(
            wide_bytes[HEADER_GAP_THRESHOLD_FACTOR_OFFSET..HEADER_GAP_THRESHOLD_FACTOR_OFFSET + 8]
                .try_into()
                .unwrap()
        ),
        13.0
    );
    let mapped = MmapPreciseEphemerisInterpolant::from_vec(wide_bytes).expect("open wide");
    assert_eq!(mapped.interpolation_options(), wide);

    let want = memory
        .position_at_j2000_seconds(gps(1), GAP_MID_HOLE_J2000_S)
        .expect("in-memory bridges the hole");
    let got = mapped
        .position_at_j2000_seconds(gps(1), GAP_MID_HOLE_J2000_S)
        .expect("mapped bridges the hole");
    assert_state_bits_eq(gps(1), GAP_MID_HOLE_J2000_S, got, want);
}

#[test]
fn precise_interpolant_store_rejects_an_unusable_gap_threshold() {
    let pristine = PreciseEphemerisInterpolant::from_sp3(&gapped_sp3())
        .to_mmap_store_bytes()
        .expect("default artifact");
    for factor in [1.0, 0.5, -1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bytes = pristine.clone();
        bytes[HEADER_GAP_THRESHOLD_FACTOR_OFFSET..HEADER_GAP_THRESHOLD_FACTOR_OFFSET + 8]
            .copy_from_slice(&factor.to_le_bytes());
        let checksum = precise_interpolant_store_checksum64(&bytes);
        bytes[HEADER_CHECKSUM_OFFSET..HEADER_CHECKSUM_OFFSET + 8]
            .copy_from_slice(&checksum.to_le_bytes());

        let err = MmapPreciseEphemerisInterpolant::from_bytes(&bytes)
            .expect_err("a factor the constructor rejects must not open");
        assert!(
            matches!(err, PreciseInterpolantStoreError::Parse { .. }),
            "factor {factor}: expected a parse rejection, got {err:?}"
        );
        assert!(
            err.to_string().contains("gap threshold factor"),
            "factor {factor}: {err}"
        );
    }
}

/// Parsed `Sp3` writes Version 3 stores (matching parsed `Sp3` bit for bit),
/// while sample-backed handles write Version 2 stores that project cleanly to
/// legacy Version 1 artifacts and keep readable compatibility across all three
/// versions.
#[test]
fn product_v3_and_sample_v2_to_v1_store_versions_are_compatible() {
    let fixtures = [
        "tests/fixtures/sp3/GAP_G01_20201760000_15M.sp3",
        COD_5M_FIXTURE,
        "tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3",
    ];
    for fixture in fixtures {
        let sp3 = Sp3::parse(&fs::read(fixture_path(fixture)).expect("read fixture"))
            .expect("parse fixture");
        assert_eq!(
            sp3.interpolation_options(),
            Sp3InterpolationOptions::default()
        );

        // 1. Sp3 -> V3 store reproduces parsed Sp3 states and variance bit for bit.
        let v3_bytes = sp3.precise_interpolant_store_bytes().expect("v3 artifact");
        assert_eq!(
            read_u16_at(&v3_bytes, HEADER_VERSION_OFFSET),
            V3_STORE_VERSION
        );
        let mapped_v3 = MmapPreciseEphemerisInterpolant::from_vec(v3_bytes).expect("open V3 store");
        assert_eq!(
            mapped_v3.interpolation_options(),
            Sp3InterpolationOptions::default()
        );
        let satellite = mapped_v3.satellites()[0];
        let epochs = sp3.epochs_j2000_seconds();
        let mid = 0.5 * (epochs[0] + epochs[1]);
        assert_state_bits_eq(
            satellite,
            mid,
            mapped_v3
                .position_at_j2000_seconds(satellite, mid)
                .expect("v3 midpoint"),
            sp3.position_at_j2000_seconds(satellite, mid)
                .expect("parsed midpoint"),
        );
        assert_eq!(
            sidereon_core::positioning::EphemerisSource::ephemeris_variance_m2(
                &mapped_v3, satellite, epochs[0], epochs[0]
            )
            .to_bits(),
            sidereon_core::positioning::EphemerisSource::ephemeris_variance_m2(
                &sp3, satellite, epochs[0], epochs[0]
            )
            .to_bits(),
            "{fixture}: V3 variance matches parsed Sp3"
        );

        // 2. Sample-backed handle -> V2 store -> projected legacy V1 store.
        let samples = PreciseEphemerisSamples::from_cubic_clock_samples_with_accuracy(
            sp3.precise_ephemeris_samples(),
            sp3.precise_ephemeris_accuracy_samples(),
        )
        .expect("sample handle with accuracy");
        let sample_handle = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples);
        let v2_bytes = sample_handle.to_mmap_store_bytes().expect("v2 artifact");
        assert_eq!(
            read_u16_at(&v2_bytes, HEADER_VERSION_OFFSET),
            V2_STORE_VERSION
        );
        let mapped_v2 =
            MmapPreciseEphemerisInterpolant::from_vec(v2_bytes.clone()).expect("open V2");
        assert_state_bits_eq(
            satellite,
            mid,
            mapped_v2
                .position_at_j2000_seconds(satellite, mid)
                .expect("v2 midpoint"),
            sample_handle
                .position_at_j2000_seconds(satellite, mid)
                .expect("sample handle midpoint"),
        );

        let legacy_bytes = project_v2_store_to_v1(&v2_bytes);
        assert_eq!(
            read_u16_at(&legacy_bytes, HEADER_VERSION_OFFSET),
            V1_STORE_VERSION
        );
        assert_eq!(
            precise_interpolant_store_checksum64(&legacy_bytes),
            legacy_v1_checksum64(&legacy_bytes),
            "{fixture}: reader checksum agrees with legacy V1 checksum"
        );
        let mapped_v1 = MmapPreciseEphemerisInterpolant::from_vec(legacy_bytes)
            .expect("open legacy V1 artifact with unknown accuracy");
        assert_eq!(
            mapped_v1.interpolation_options(),
            Sp3InterpolationOptions::default()
        );
        assert_state_bits_eq(
            satellite,
            mid,
            mapped_v1
                .position_at_j2000_seconds(satellite, mid)
                .expect("v1 midpoint"),
            sample_handle
                .position_at_j2000_seconds(satellite, mid)
                .expect("sample handle midpoint"),
        );
        assert_eq!(
            sidereon_core::positioning::EphemerisSource::ephemeris_variance_m2(
                &mapped_v1, satellite, epochs[0], epochs[0]
            ),
            0.0,
            "{fixture}: V1 accuracy is unknown and retains the zero-variance fallback"
        );
    }
}

#[test]
fn v2_store_with_explicit_default_factor_spans_irregular_intervals() {
    let product = gapped_sp3();
    let samples =
        PreciseEphemerisSamples::from_cubic_clock_samples(product.precise_ephemeris_samples())
            .expect("cubic clock samples")
            .with_interpolation_options(Sp3InterpolationOptions::default().with_extrapolate(true));
    let factor = Sp3InterpolationOptions::new(1.5).unwrap();
    let bytes = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples)
        .with_interpolation_options(factor)
        .to_mmap_store_bytes()
        .expect("V2 artifact");
    assert_eq!(read_u16_at(&bytes, HEADER_VERSION_OFFSET), V2_STORE_VERSION);
    let mapped = MmapPreciseEphemerisInterpolant::from_vec(bytes).expect("open V2");
    assert_eq!(mapped.interpolation_options(), factor);
    let mapped = mapped.with_extrapolate(true);

    let satellite = gps(1);
    let limit = product.epochs_j2000_seconds().last().unwrap() + 900.0;
    for query in [GAP_MID_HOLE_J2000_S, limit] {
        assert_state_bits_eq(
            satellite,
            query,
            mapped.position_at_j2000_seconds(satellite, query).unwrap(),
            samples.position_at_j2000_seconds(satellite, query).unwrap(),
        );
    }
    assert_eq!(
        mapped.position_at_j2000_seconds(satellite, limit.next_up()),
        Err(Error::EpochOutOfRange),
    );
}

#[test]
fn projected_v1_preserves_a_non_default_gap_threshold() {
    let sp3 = gapped_sp3();
    let samples = PreciseEphemerisSamples::from_cubic_clock_samples_with_accuracy(
        sp3.precise_ephemeris_samples(),
        sp3.precise_ephemeris_accuracy_samples(),
    )
    .expect("sample source");
    let mut v2_bytes = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples)
        .to_mmap_store_bytes()
        .expect("default V2 artifact");
    write_u64_at(
        &mut v2_bytes,
        HEADER_GAP_THRESHOLD_FACTOR_OFFSET,
        13.0_f64.to_bits(),
    );
    let v2_checksum = precise_interpolant_store_checksum64(&v2_bytes);
    write_u64_at(&mut v2_bytes, HEADER_CHECKSUM_OFFSET, v2_checksum);

    let v1_bytes = project_v2_store_to_v1(&v2_bytes);
    assert_eq!(
        read_u16_at(&v1_bytes, HEADER_VERSION_OFFSET),
        V1_STORE_VERSION
    );
    let mapped = MmapPreciseEphemerisInterpolant::from_vec(v1_bytes)
        .expect("open projected V1 with non-default gap policy");
    assert_eq!(
        mapped.interpolation_options(),
        Sp3InterpolationOptions::new(13.0).expect("valid gap policy")
    );
}

#[test]
fn v3_store_and_cached_handle_match_parsed_sp3_across_whole_product_gap_and_utc_leap() {
    // 1. Whole-product gap: remove epochs 30..=40 from GRG and verify parsed == cached == mapped
    //    at 90 s past epoch 29 (spanning the gap).
    let raw = fs::read_to_string(fixture_path(
        "tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3",
    ))
    .expect("read GRG");
    let mut gapped_text = String::with_capacity(raw.len());
    let mut epoch_idx: Option<usize> = None;
    let mut in_body = false;
    for line in raw.lines() {
        if !in_body {
            if line.starts_with("* ") {
                in_body = true;
            } else {
                gapped_text.push_str(line);
                gapped_text.push('\n');
                continue;
            }
        }
        if line.starts_with("EOF") {
            gapped_text.push_str(line);
            gapped_text.push('\n');
            break;
        }
        if line.starts_with("* ") {
            epoch_idx = Some(epoch_idx.map_or(0, |i| i + 1));
        }
        if epoch_idx.is_some_and(|i| !(30..=40).contains(&i)) {
            gapped_text.push_str(line);
            gapped_text.push('\n');
        }
    }
    let gapped = Sp3::parse(gapped_text.as_bytes()).expect("parse gapped GRG");
    let cached = PreciseEphemerisInterpolant::from_sp3(&gapped);
    let mapped = MmapPreciseEphemerisInterpolant::from_vec(
        cached.to_mmap_store_bytes().expect("v3 gapped store"),
    )
    .expect("open v3 gapped store");
    let query_s = gapped.epochs_j2000_seconds()[29] + 90.0;
    let g01 = gps(1);
    let p = gapped
        .position_at_j2000_seconds(g01, query_s)
        .expect("parsed");
    let c = cached
        .position_at_j2000_seconds(g01, query_s)
        .expect("cached");
    let m = mapped
        .position_at_j2000_seconds(g01, query_s)
        .expect("mapped");
    assert_state_bits_eq(g01, query_s, c, p);
    assert_state_bits_eq(g01, query_s, m, p);

    // 2. UTC product spanning the 2016-12-31 23:59:60 positive leap second:
    //    parsed == cached == mapped for both 23:59:59 and 23:59:60 Instant queries.
    let mut utc_text = String::from(
        "#cP2016 12 31 23 59 54.00000000      12 ORBIT IGS14 FIT  TST\n\
         ## 1930 518394.00000000     1.00000000 57753 0.9999305555556\n\
         +    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
         ++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
         %c G  cc UTC ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n\
         %f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         /* UTC LEAP SECOND TEST\n",
    );
    let timestamps = [
        (2016, 12, 31, 23, 59, 54.0),
        (2016, 12, 31, 23, 59, 55.0),
        (2016, 12, 31, 23, 59, 56.0),
        (2016, 12, 31, 23, 59, 57.0),
        (2016, 12, 31, 23, 59, 58.0),
        (2016, 12, 31, 23, 59, 59.0),
        (2016, 12, 31, 23, 59, 60.0),
        (2017, 1, 1, 0, 0, 0.0),
        (2017, 1, 1, 0, 0, 1.0),
        (2017, 1, 1, 0, 0, 2.0),
        (2017, 1, 1, 0, 0, 3.0),
        (2017, 1, 1, 0, 0, 4.0),
    ];
    for (idx, (y, mo, d, h, mi, s)) in timestamps.iter().enumerate() {
        let t = idx as f64;
        let x = 26_560.0 + 0.5 * t;
        let y_km = 1_000.0 + 0.25 * t;
        let z_km = 2_000.0 - 0.125 * t;
        let clk = 10.0 + 0.5 * t;
        utc_text.push_str(&format!(
            "*  {y:4} {mo:2} {d:2} {h:2} {mi:2} {s:11.8}\nPG01{x:14.6}{y_km:14.6}{z_km:14.6}{clk:14.6}\n"
        ));
    }
    utc_text.push_str("EOF\n");
    let utc_sp3 = Sp3::parse(utc_text.as_bytes()).expect("parse UTC leap SP3");
    let utc_cached = PreciseEphemerisInterpolant::from_sp3(&utc_sp3);
    let utc_mapped = MmapPreciseEphemerisInterpolant::from_vec(
        utc_cached.to_mmap_store_bytes().expect("v3 UTC store"),
    )
    .expect("open v3 UTC store");
    for label_idx in [5usize, 6usize, 7usize] {
        let instant = utc_sp3.epochs[label_idx];
        let p = utc_sp3.position(g01, instant).expect("parsed UTC");
        let c = utc_cached.position(g01, instant).expect("cached UTC");
        let m = utc_mapped.position(g01, instant).expect("mapped UTC");
        assert_state_bits_eq(g01, label_idx as f64, c, p);
        assert_state_bits_eq(g01, label_idx as f64, m, p);
    }
}
