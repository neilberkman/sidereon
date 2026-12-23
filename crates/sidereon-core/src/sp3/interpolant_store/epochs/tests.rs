use std::fmt::Write as _;

use super::super::{read_u16, HEADER_VERSION_OFFSET};
use super::*;
use crate::astro::time::convert::{instant_to_j2000_seconds, TimeConversionError};
use crate::astro::time::model::InstantRepr;
use crate::sp3::{
    PreciseEphemerisInterpolant, PreciseEphemerisSample, PreciseEphemerisSamples, Sp3,
};
use crate::GnssSystem;

fn satellite() -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, 1).expect("satellite")
}

/// A product of one satellite with a record at each epoch line.
fn product(scale: &str, labels: &[String]) -> Sp3 {
    let mut text = format!(
        "#cP2016 12 31 23 59 54.00000000      12 ORBIT IGS14 FIT  TST
## 1930 518394.00000000     1.00000000 57753 0.9999305555556
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc {scale} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
"
    );
    for (index, label) in labels.iter().enumerate() {
        let step = index as f64;
        write!(
            text,
            "*  {label}\nPG01{:14.6}{:14.6}{:14.6}{:14.6}\n",
            26_560.0 + 0.5 * step,
            1_000.0 + 0.25 * step,
            2_000.0 - 0.125 * step,
            10.0 + 0.5 * step
        )
        .expect("write to a string");
    }
    text.push_str("EOF\n");
    Sp3::parse_str(&text).expect("product")
}

fn store_of(interpolant: &PreciseEphemerisInterpolant) -> MmapPreciseEphemerisInterpolant<'static> {
    let bytes = interpolant.to_mmap_store_bytes().expect("store");
    MmapPreciseEphemerisInterpolant::from_vec(bytes).expect("open the store")
}

fn instant_bits(epoch: &Instant) -> (TimeScale, i128, u64, u64) {
    match epoch.repr {
        InstantRepr::Nanos(nanos) => (epoch.scale, nanos, 0, 0),
        InstantRepr::JulianDate(split) => (
            epoch.scale,
            i128::MIN,
            split.jd_whole.to_bits(),
            split.fraction.to_bits(),
        ),
    }
}

fn assert_epochs_of(sp3: &Sp3) {
    let store = store_of(&PreciseEphemerisInterpolant::from_sp3(sp3));
    let epochs = store.product_epochs().expect("labels");
    assert_eq!(epochs.len(), sp3.epochs.len());
    for (epoch, source) in epochs.iter().zip(&sp3.epochs) {
        assert_eq!(instant_bits(epoch), instant_bits(source), "{source:?}");
    }
}

/// Seconds of a minute with every kind of fraction the epoch line can hold.
const SECONDS: [&str; 9] = [
    " 0.00000000",
    " 0.00000001",
    " 0.33333333",
    "17.99999999",
    "18.00000000",
    "29.12345678",
    "36.99999999",
    "37.50000000",
    "59.00000001",
];

#[test]
fn product_epochs_are_the_epochs_of_the_product() {
    for scale in ["GPS", "TAI", "GAL", "BDT", "QZS", "UTC", "GLO"] {
        for day in [
            "1980  1  6",
            "1999 12 31",
            "2000  1  1",
            "2016 12 31",
            "2017  1  1",
            "2024  2 29",
        ] {
            let labels: Vec<String> = ["0  0", "2 59", "3  0", "11 59", "12  0", "23 59"]
                .iter()
                .flat_map(|clock| SECONDS.map(|second| format!("{day} {clock:>5} {second}")))
                .collect();
            assert_epochs_of(&product(scale, &labels));
        }
    }
}

#[test]
fn product_epochs_keep_leap_second_labels() {
    // The end of the UTC minute that holds the inserted time, and the start of
    // the next: whole leap seconds, the 0.1 s of 1965 and 0.107758 s of 1971.
    for (scale, before, after, inserted) in [
        ("UTC", "2016 12 31 23 59", "2017  1  1  0  0", "60.99999999"),
        ("GLO", "2017  1  1  2 59", "2017  1  1  3  0", "60.99999999"),
        ("UTC", "1972  6 30 23 59", "1972  7  1  0  0", "60.99999999"),
        ("UTC", "1971 12 31 23 59", "1972  1  1  0  0", "60.10000000"),
        ("GLO", "1972  1  1  2 59", "1972  1  1  3  0", "60.10000000"),
        ("UTC", "1965  6 30 23 59", "1965  7  1  0  0", "60.09999999"),
    ] {
        let labels: Vec<String> = [
            (before, "58.00000000"),
            (before, "59.99999999"),
            (before, "60.00000000"),
            (before, "60.00000001"),
            (before, "60.05000000"),
            (before, inserted),
            (after, " 0.00000000"),
            (after, " 0.00000001"),
            (after, " 1.25000000"),
        ]
        .iter()
        .map(|(minute, second)| format!("{minute} {second}"))
        .collect();
        assert_epochs_of(&product(scale, &labels));
    }
    // Seconds that are not 60 plus the nearest number to their decimals.
    for (scale, label) in [
        ("GLO", "2009  1  1  2 59 60.31737386"),
        ("UTC", "1972  6 30 23 59 60.01727086"),
        ("UTC", "2016 12 31 23 59 60.01727086"),
    ] {
        assert_epochs_of(&product(scale, &[label.to_string()]));
    }
}

#[test]
fn product_epochs_go_back_before_the_leap_second_table() {
    for scale in ["UTC", "GLO"] {
        for day in [
            "1950  3  1",
            "1960 12 31",
            "1961  1  1",
            "1961  7 31",
            "1961  8  1",
            "1963 10 31",
            "1968  1 31",
            "1968  2  1",
            "1971 12 31",
        ] {
            let labels: Vec<String> = [" 0  0", " 3  0", "12  0", "20 59", "23 58"]
                .iter()
                .flat_map(|clock| SECONDS.map(|second| format!("{day} {clock} {second}")))
                .collect();
            assert_epochs_of(&product(scale, &labels));
        }
    }
}

fn samples(epochs: &[Instant]) -> PreciseEphemerisInterpolant {
    let samples: Vec<_> = epochs
        .iter()
        .enumerate()
        .map(|(index, &epoch)| {
            PreciseEphemerisSample::new(
                satellite(),
                epoch,
                [26.0e6 + index as f64, 1.0e6, 2.0e6],
                Some(1.0e-5),
            )
        })
        .collect();
    PreciseEphemerisInterpolant::from_precise_ephemeris_samples(
        &PreciseEphemerisSamples::from_samples(samples).expect("samples"),
    )
}

#[test]
fn product_epochs_of_samples_are_stored_as_the_same_numbers() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for scale in [TimeScale::Gpst, TimeScale::Utc, TimeScale::Glonasst] {
        for start_s in [536_457_600_i64, 0, -900_000_000, -1_300_000_000] {
            // Nanoseconds, off the 10 ns grid.
            let nanos: Vec<Instant> = (0..200)
                .map(|index| {
                    let second = i128::from(start_s + 450 * index);
                    let nano = 1 + i128::from(next() % 99_999_999) * 10;
                    Instant::from_nanos(scale, second * 1_000_000_000 + nano)
                })
                .collect();
            let epochs = store_of(&samples(&nanos)).product_epochs().expect("labels");
            assert_eq!(epochs, nanos, "{scale:?} {start_s}");

            // Day fractions that are no decimal number of seconds.
            let splits: Vec<Instant> = (0..200)
                .map(|index| {
                    let day = 2_451_544.5 + (start_s / 86_400) as f64 + (index / 20) as f64;
                    let fraction = (f64::from(index % 20)
                        + (next() >> 11) as f64 / (1_u64 << 53) as f64)
                        / 20.0;
                    julian(scale, day, fraction).expect("split")
                })
                .collect();
            let store = store_of(&samples(&splits));
            let epochs = store.product_epochs().expect("labels");
            let MmapBacking::Product(product) = &store.backing else {
                panic!("a product store");
            };
            for (&epoch, &stored) in epochs.iter().zip(&product.epochs) {
                assert!(is_stored_as(epoch, stored), "{epoch:?}");
            }
        }
    }
}

#[test]
fn product_epochs_convert_to_seconds() {
    let labels = [
        "2016 12 31 23 59 59.25000000",
        "2016 12 31 23 59 60.25000000",
        "2017  1  1  0  0  0.25000000",
    ]
    .map(String::from);
    let store = store_of(&PreciseEphemerisInterpolant::from_sp3(&product(
        "UTC", &labels,
    )));
    let seconds: Vec<_> = store
        .product_epochs()
        .expect("labels")
        .into_iter()
        .map(instant_to_j2000_seconds)
        .collect();
    assert_eq!(seconds[0], Ok(536_500_799.25));
    assert!(matches!(
        seconds[1],
        Err(TimeConversionError::InvalidLeapSecond { .. })
    ));
    assert_eq!(seconds[2], Ok(536_500_800.25));
}

#[test]
fn product_records_are_the_records_of_the_product() {
    let bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    ))
    .expect("read SP3 fixture");
    let sp3 = Sp3::parse(&bytes).expect("parse SP3");
    let store = store_of(&PreciseEphemerisInterpolant::from_sp3(&sp3));
    assert_epochs_of(&sp3);
    let mut positions = 0;
    let mut clocks = 0;
    for &sat in store.satellites() {
        let records = store.product_records(sat).expect("records");
        assert!(records
            .windows(2)
            .all(|pair| pair[0].epoch_index < pair[1].epoch_index));
        let mut records = records.into_iter().peekable();
        for epoch_index in 0..sp3.epoch_count() {
            let record = records.next_if(|record| record.epoch_index == epoch_index);
            let Ok(state) = sp3.state(sat, epoch_index) else {
                assert_eq!(record.and_then(|record| record.position_ecef_m), None);
                continue;
            };
            let record = record.expect("a record of the state");
            assert_eq!(record.position_ecef_m, Some(state.position.as_array()));
            assert_eq!(record.clock_s, state.clock_s);
            assert_eq!(record.clock_event, state.flags.clock_event);
            positions += 1;
            clocks += usize::from(record.clock_s.is_some());
        }
        assert_eq!(records.next(), None);
    }
    assert!(positions > 1_000 && clocks > 1_000);
    let absent = GnssSatelliteId::new(GnssSystem::Sbas, 20).expect("satellite");
    assert_eq!(
        store.product_records(absent),
        Err(PreciseStoreEpochError::UnknownSatellite(absent))
    );
}

#[test]
fn product_records_keep_a_clock_without_a_position() {
    let labels = [
        "2020  1  1  0  0  0.00000000",
        "2020  1  1  0 15  0.00000000",
    ]
    .map(String::from);
    let text = product("GPS", &labels).to_sp3_string().expect("text");
    let (head, tail) = text.rsplit_once("PG01").expect("a record");
    let clock = &tail[42..];
    let text = format!("{head}PG01{:14.6}{:14.6}{:14.6}{clock}", 0.0, 0.0, 0.0);
    let sp3 = Sp3::parse_str(&text).expect("product");
    let store = store_of(&PreciseEphemerisInterpolant::from_sp3(&sp3));
    let records = store.product_records(satellite()).expect("records");
    assert_eq!(records.len(), 2);
    assert!(records[0].position_ecef_m.is_some());
    assert_eq!(records[1].position_ecef_m, None);
    assert_eq!(records[1].clock_s, Some(10.5 * 1.0e-6));
}

#[test]
fn stores_without_a_product_axis_are_refused() {
    let epochs: Vec<Instant> = (0..20)
        .map(|index| Instant::from_nanos(TimeScale::Gpst, 900_000_000_000 * index))
        .collect();
    let cubic: Vec<_> = epochs
        .iter()
        .map(|&epoch| {
            PreciseEphemerisSample::new(satellite(), epoch, [26.0e6, 1.0e6, 2.0e6], Some(1.0e-5))
        })
        .collect();
    let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(cubic).expect("samples");
    let store = store_of(&PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&cubic));
    let refused = PreciseStoreEpochError::NoProductEpochs { version: 2 };
    assert_eq!(store.product_epochs(), Err(refused));
    assert_eq!(store.product_records(satellite()), Err(refused));

    // The axis of a UTC product before Version 5 is another one.
    let labels = [
        "2016 12 31 23 59 59.00000000",
        "2017  1  1  0  0  0.00000000",
    ]
    .map(String::from);
    let mut store = store_of(&PreciseEphemerisInterpolant::from_sp3(&product(
        "UTC", &labels,
    )));
    assert_eq!(read_u16(store.as_bytes(), HEADER_VERSION_OFFSET), Ok(6));
    for version in [3, 4] {
        let MmapBacking::Product(product) = &mut store.backing else {
            panic!("a product store");
        };
        product.version = version;
        let refused = PreciseStoreEpochError::NoProductEpochs { version };
        assert_eq!(store.product_epochs(), Err(refused));
        assert_eq!(store.product_records(satellite()), Err(refused));
    }
}

#[test]
fn an_epoch_no_label_gives_is_named() {
    let labels = [
        "2020  1  1  0  0  0.00000000",
        "2020  1  1  0 15  0.00000000",
    ]
    .map(String::from);
    let mut store = store_of(&PreciseEphemerisInterpolant::from_sp3(&product(
        "GPS", &labels,
    )));
    let MmapBacking::Product(product) = &mut store.backing else {
        panic!("a product store");
    };
    let (whole, _) = product.epochs[1].parts();
    product.epochs[1] = RtklibEpoch::from_raw_parts(whole, -0.25);
    assert_eq!(
        store.product_epochs(),
        Err(PreciseStoreEpochError::UnknownLabel { index: 1 })
    );
}
