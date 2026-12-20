#![no_main]

use libfuzzer_sys::fuzz_target;
use sidereon_core::astro::spk::{
    evaluate_type12_state, evaluate_type13_state, evaluate_type14_state, evaluate_type15_state,
    evaluate_type17_state, evaluate_type18_state, evaluate_type19_state, evaluate_type1_state,
    evaluate_type5_state, evaluate_type8_state, evaluate_type9_state, parse_daf_spk, DafByteOrder,
    Spk, SpkSegmentDescriptor,
};

fuzz_target!(|data: &[u8]| {
    // Exercise segment readers even when there is no valid DAF header.
    if let Some((&selector, words)) = data.split_first() {
        let readers = [
            (1, evaluate_type1_state as fn(_, _, _, _) -> _),
            (5, evaluate_type5_state),
            (8, evaluate_type8_state),
            (9, evaluate_type9_state),
            (12, evaluate_type12_state),
            (13, evaluate_type13_state),
            (14, evaluate_type14_state),
            (15, evaluate_type15_state),
            (17, evaluate_type17_state),
            (18, evaluate_type18_state),
            (19, evaluate_type19_state),
        ];
        let (data_type, read) = readers[usize::from(selector >> 1) % readers.len()];
        let order = if selector & 1 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        if let Ok(end_address) = i32::try_from(words.len() / 8) {
            let segment = SpkSegmentDescriptor {
                name: String::new(),
                start_et: -1.0,
                stop_et: 1.0,
                target: 1,
                center: 0,
                frame: 1,
                data_type,
                start_address: 1,
                end_address,
            };
            if let Ok(state) = read(words, order, &segment, 0.0) {
                assert!(state
                    .position_km
                    .into_iter()
                    .chain(state.velocity_km_s)
                    .all(f64::is_finite));
            }
        }
    }
    let _ = parse_daf_spk(data);

    let Ok(spk) = Spk::from_bytes(data) else {
        return;
    };

    for segment in spk.segments().iter().take(16) {
        let mid = 0.5 * (segment.start_et + segment.stop_et);
        for et in [
            segment.start_et,
            segment.stop_et,
            mid,
            0.0,
            f64::NAN,
            f64::INFINITY,
        ] {
            let _ = spk.spk_state(segment.target, segment.center, et);
        }
    }
});
