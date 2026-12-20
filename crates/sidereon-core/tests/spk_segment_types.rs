#![cfg(sidereon_repo_tests)]

use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};
use sidereon_core::astro::spk::{
    evaluate_type12_state, evaluate_type13_state, evaluate_type14_state, evaluate_type15_state,
    evaluate_type17_state, evaluate_type18_state, evaluate_type19_state, evaluate_type1_state,
    evaluate_type5_state, evaluate_type8_state, evaluate_type9_state, DafByteOrder, Spk, SpkError,
    SpkKernels, SpkSegmentDescriptor, SpkStateVector,
};
use std::io::Read;

const LITTLE: &[u8] = include_bytes!("fixtures/spk/segment_types.bsp.gz");
const BIG: &[u8] = include_bytes!("fixtures/spk/segment_types_big.bsp.gz");
const ORACLE: &str = include_str!("fixtures/spk/segment_types.txt");

fn decompress(data: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    GzDecoder::new(data).read_to_end(&mut bytes).unwrap();
    bytes
}

type Evaluator =
    fn(&[u8], DafByteOrder, &SpkSegmentDescriptor, f64) -> Result<SpkStateVector, SpkError>;

fn evaluator(kind: i32) -> Evaluator {
    match kind {
        1 => evaluate_type1_state,
        5 => evaluate_type5_state,
        8 => evaluate_type8_state,
        9 => evaluate_type9_state,
        12 => evaluate_type12_state,
        13 => evaluate_type13_state,
        14 => evaluate_type14_state,
        15 => evaluate_type15_state,
        17 => evaluate_type17_state,
        18 => evaluate_type18_state,
        19 => evaluate_type19_state,
        _ => panic!("unexpected fixture segment type {kind}"),
    }
}

#[test]
fn spk_segment_types_match_cspice() {
    let mut lines = ORACLE.lines();
    let meta: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    let bytes = [decompress(LITTLE), decompress(BIG)];
    let mut kernels = SpkKernels::new();
    for (key, bytes) in ["segment_types_sha256", "segment_types_big_sha256"]
        .into_iter()
        .zip(&bytes)
    {
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            meta[key].as_str().unwrap()
        );
        kernels.push_bytes(bytes).unwrap();
    }
    let bits = |word| u64::from_str_radix(word, 16).unwrap();
    let rows = lines.collect::<Vec<_>>();
    let mut failures = Vec::new();
    std::thread::scope(|scope| {
        let kernels = &kernels;
        let bytes = &bytes;
        let mut workers = Vec::new();
        for rows in rows.chunks(100) {
            workers.push(scope.spawn(move || {
                let mut failures = Vec::new();
                for row in rows {
                    let mut fields = row.split_ascii_whitespace();
                    let [kind, target, center, frame]: [i32; 4] =
                        core::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
                    let et = f64::from_bits(bits(fields.next().unwrap()));
                    let expected: [u64; 6] = core::array::from_fn(|_| bits(fields.next().unwrap()));
                    let check = |result: Result<_, SpkError>| {
                        result.map(|(position, velocity): ([f64; 3], [f64; 3])| {
                            let [x, y, z] = position;
                            let [vx, vy, vz] = velocity;
                            [x, y, z, vx, vy, vz].map(f64::to_bits)
                        })
                    };
                    for (kernel, data) in kernels.kernels().iter().zip(bytes) {
                        let order = kernel.file_record().byte_order;
                        let result = check(kernel.spk_state_in_frame(target, center, et, frame)
                            .map(|s| (s.position_km, s.velocity_km_s)));
                        if result.as_ref().ok() != Some(&expected) {
                            failures.push(format!("{kind} {target} wrt {center}, frame {frame}, {et:?} {order:?}: {result:x?} expected {expected:x?}"));
                        }
                        if let Some(segment) = kernel.segments().iter().rev().find(|s| s.target == target && s.center == center && s.frame == frame) {
                            let direct = check(evaluator(kind)(data, order, segment, et)
                                .map(|s| (s.position_km, s.velocity_km_s)));
                            // SPKGEO subtracts its zero observer state.
                            if direct.as_ref().ok() != Some(&expected) {
                                failures.push(format!("{kind} {target} {et:?} direct: {direct:x?} expected {expected:x?}"));
                            }
                        }
                    }
                    let combined = check(kernels.spk_state_in_frame(target, center, et, frame)
                        .map(|s| (s.position_km, s.velocity_km_s)));
                    if combined.as_ref().ok() != Some(&expected) {
                        failures.push(format!("{kind} {target} wrt {center}, frame {frame}, {et:?} kernel set: {combined:x?}"));
                    }
                }
                failures
            }));
        }
        for worker in workers {
            failures.extend(worker.join().unwrap());
        }
    });
    assert!(
        failures.is_empty(),
        "{} mismatches\n{}",
        failures.len(),
        failures.into_iter().take(24).collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn spk_segment_types_reject_truncated_records_and_outside_coverage() {
    let bytes = decompress(LITTLE);
    let kernel = Spk::from_bytes(&bytes).unwrap();
    let order = kernel.file_record().byte_order;
    for segment in kernel.segments() {
        let evaluate = evaluator(segment.data_type);
        let et = segment.start_et;
        let start_byte = (segment.start_address as usize - 1) * 8;
        let end_byte = segment.end_address as usize * 8;
        for cut in (start_byte..end_byte).step_by(8).chain([end_byte - 1]) {
            assert!(
                matches!(
                    evaluate(&bytes[..cut], order, segment, et),
                    Err(SpkError::Truncated { .. })
                ),
                "{} cut at {cut}",
                segment.name
            );
        }
        for et in [segment.start_et.next_down(), segment.stop_et.next_up()] {
            assert!(matches!(
                evaluate(&bytes, order, segment, et),
                Err(SpkError::OutOfCoverage { .. })
            ));
        }
    }
}

#[test]
fn spk_segment_types_reject_invalid_controls() {
    let bytes = decompress(LITTLE);
    let kernel = Spk::from_bytes(&bytes).unwrap();
    let order = kernel.file_record().byte_order;
    for segment in kernel.segments() {
        let n = segment.end_address as usize - 1;
        let first = segment.start_address as usize - 1;
        let fields: &[(usize, &[f64])] = match segment.data_type {
            1 => &[(n, &[0.0, -1.0, 1e20]), (first + 67, &[0.0, -1.0, 16.0])],
            5 => &[(n, &[0.0, -1.0, 1e20]), (n - 1, &[0.0, -1.0, f64::NAN])],
            8 | 9 | 12 | 13 => &[(n, &[0.0, -1.0, 1e20]), (n - 1, &[-1.0, 28.0, 1e20])],
            14 => &[(n, &[0.0, -1.0, 1e20]), (first, &[0.0, -1.0, 1e20])],
            15 => &[
                (first + 7, &[0.0, -1.0, f64::NAN]),
                (first + 13, &[0.0, -1.0]),
            ],
            17 => &[(first + 1, &[0.0, -1.0, f64::NAN])],
            18 => &[
                (n, &[0.0, -1.0, 1e20]),
                (n - 1, &[0.0, 1.0, 32.0]),
                (n - 2, &[-1.0, 2.0]),
            ],
            19 => &[
                (n, &[0.0, -1.0, 1e20]),
                (n - 1, &[0.0, 2.0]),
                (n - 2, &[0.0, 1e20]),
            ],
            _ => unreachable!(),
        };
        for &(offset, values) in fields {
            for &value in values {
                let mut malformed = bytes.clone();
                malformed[offset * 8..(offset + 1) * 8].copy_from_slice(&value.to_le_bytes());
                let result =
                    evaluator(segment.data_type)(&malformed, order, segment, segment.start_et);
                assert!(
                    matches!(
                        result,
                        Err(SpkError::InvalidSegmentLayout { .. }
                            | SpkError::InvalidDoubleField { .. })
                    ),
                    "{} word {offset} set to {value}: {result:?}",
                    segment.name
                );
            }
        }
    }
}

#[test]
fn spk_segment_types_reject_unordered_epochs_and_unknown_frames() {
    let bytes = decompress(LITTLE);
    let kernel = Spk::from_bytes(&bytes).unwrap();
    for segment in kernel.segments() {
        let evaluate = evaluator(segment.data_type);
        let mut descriptor = segment.clone();
        descriptor.frame = 100_001;
        assert!(matches!(
            evaluate(
                &bytes,
                DafByteOrder::LittleEndian,
                &descriptor,
                descriptor.start_et
            ),
            Err(SpkError::NonInertialFrameRotation { from: 100_001, .. })
        ));
        let mut damaged = bytes.clone();
        let end = segment.end_address as usize;
        let start = segment.start_address as usize - 1;
        let word = |index: usize| {
            f64::from_le_bytes(bytes[index * 8..(index + 1) * 8].try_into().unwrap()) as usize
        };
        let epoch = match segment.data_type {
            1 if word(end - 1) >= 2 => start + word(end - 1) * 71,
            5 | 9 | 13 if word(end - 1) >= 2 => start + word(end - 1) * 6,
            14 if word(end - 11) >= 2 => start + word(end - 12),
            18 => start + word(end - 1) * if word(end - 3) == 0 { 12 } else { 6 },
            19 => {
                let count = word(end - 1);
                end - 2 - 2 * (count + 1) - count / 100
            }
            _ => continue,
        };
        let next = bytes[(epoch + 1) * 8..(epoch + 2) * 8]
            .try_into()
            .unwrap_or([0; 8]);
        damaged[epoch * 8..(epoch + 1) * 8].copy_from_slice(&next);
        assert!(
            matches!(
                evaluate(
                    &damaged,
                    DafByteOrder::LittleEndian,
                    segment,
                    segment.start_et
                ),
                Err(SpkError::InvalidDoubleField { .. })
            ),
            "{}",
            segment.name
        );
    }
}

#[test]
fn galileo_type1_excerpt_matches_cspice() {
    let bytes = include_bytes!("fixtures/spk/galileo_type1.bsp");
    let mut lines = include_str!("fixtures/spk/galileo_type1.txt").lines();
    let metadata: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        metadata["excerpt_sha256"].as_str().unwrap()
    );
    let kernel = Spk::from_bytes(bytes).unwrap();
    assert_eq!(kernel.segments().len(), 1);
    assert_eq!(kernel.segments()[0].frame, 11);
    for line in lines {
        let mut fields = line.split_ascii_whitespace();
        let [kind, target, center, frame]: [i32; 4] =
            core::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
        let et = f64::from_bits(u64::from_str_radix(fields.next().unwrap(), 16).unwrap());
        let expected: [u64; 6] =
            core::array::from_fn(|_| u64::from_str_radix(fields.next().unwrap(), 16).unwrap());
        assert_eq!(kind, 1);
        let state = kernel
            .spk_state_in_frame(target, center, et, frame)
            .unwrap();
        let [x, y, z] = state.position_km;
        let [vx, vy, vz] = state.velocity_km_s;
        assert_eq!(
            [x, y, z, vx, vy, vz].map(f64::to_bits),
            expected,
            "ET {et:?}, frame {frame}"
        );
    }
}

#[test]
fn spk_type14_reads_legacy_generic_metadata() {
    let words: [f64; 26] = [
        1.0, // NCOEFF
        90.0, 5.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,  // packet
        85.0, // reference epoch
        0.0, 1.0, 10.0, 0.0, 3.0, 9.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 8.0,
        15.0, // legacy marker counts metadata words alone
    ];
    let bytes = words
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect::<Vec<_>>();
    let segment = SpkSegmentDescriptor {
        name: "LEGACY TYPE 14".into(),
        start_et: 85.0,
        stop_et: 95.0,
        target: 1,
        center: 0,
        frame: 1,
        data_type: 14,
        start_address: 1,
        end_address: 26,
    };
    let state = evaluate_type14_state(&bytes, DafByteOrder::LittleEndian, &segment, 92.0).unwrap();
    assert_eq!(
        state.position_km.map(f64::to_bits),
        [1.0_f64, 2.0, 3.0].map(f64::to_bits)
    );
    assert_eq!(
        state.velocity_km_s.map(f64::to_bits),
        [4.0_f64, 5.0, 6.0].map(f64::to_bits)
    );
}
