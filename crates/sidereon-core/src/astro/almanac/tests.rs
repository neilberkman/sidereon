use super::*;
use crate::astro::frames::transforms::GeodeticStationKm;
use crate::astro::passes::EventTime;

fn spk() -> Spk {
    Spk::from_bytes(include_bytes!(
        "../../../tests/fixtures/almanac/almanac_de421.spk"
    ))
    .expect("almanac SPK fixture")
}

fn utc(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: i32,
    microsecond: i32,
) -> UtcInstant {
    UtcInstant::from_utc(year, month, day, hour, minute, second, microsecond).expect("valid UTC")
}

fn seconds_between_abs(a: UtcInstant, b: UtcInstant) -> f64 {
    (a.unix_microseconds() - b.unix_microseconds()).abs() as f64 / 1_000_000.0
}

fn assert_within(actual: UtcInstant, expected: UtcInstant, tolerance_seconds: f64, label: &str) {
    let error = seconds_between_abs(actual, expected);
    assert!(
        error <= tolerance_seconds,
        "{label} time error {error} s exceeds {tolerance_seconds} s"
    );
}

/// The default step and tolerance give the events of a year within a second.
#[test]
fn default_search_settings_are_accurate_to_a_second() {
    let spk = spk();
    let source = EphemerisSource::Spk(&spk);
    let (start, end) = (utc(2025, 1, 1, 0, 0, 0, 0), utc(2026, 1, 1, 0, 0, 0, 0));
    let find = |tolerance_s| {
        seasons(source, start, end, DEFAULT_STEP_SECONDS, tolerance_s)
            .expect("seasons")
            .into_iter()
            .map(|event| event.time)
            .collect::<Vec<_>>()
    };
    let (default, fine) = (find(DEFAULT_TIME_TOLERANCE_SECONDS), find(0.001));
    assert_eq!((default.len(), fine.len()), (4, 4));
    for (default, fine) in default.into_iter().zip(fine) {
        assert_within(default, fine, 1.0, "season");
    }
}

fn greenwich() -> GeodeticStationKm {
    GeodeticStationKm {
        latitude_deg: 51.4769,
        longitude_deg: 0.0,
        altitude_km: 0.046,
    }
}

fn reference_events() -> serde_json::Value {
    serde_json::from_str(include_str!("../../../tests/fixtures/skyfield_events.json")).unwrap()
}

#[test]
fn seasons_match_reference_2025() {
    let spk = spk();
    let events = seasons(
        EphemerisSource::Spk(&spk),
        utc(2025, 1, 1, 0, 0, 0, 0),
        utc(2026, 1, 1, 0, 0, 0, 0),
        21_600.0,
        0.001,
    )
    .unwrap();
    let actual: Vec<_> = events
        .iter()
        .map(|e| (e.time.unix_microseconds(), e.kind as u8))
        .collect();
    let expected: Vec<(i64, u8)> =
        serde_json::from_value(reference_events()["almanac"]["seasons"].clone()).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn seasons_at_window_edges_match_reference() {
    // Windows that start or end within 40 us of the March 2025 equinox.
    // Event times stay within the requested window: when the window ends on
    // the event, the reference reports the TT of the window end, whose UTC
    // can fall a microsecond after it.
    let spk = spk();
    let reference = reference_events();
    let windows = reference["almanac"]["seasons_window_edges"]
        .as_array()
        .unwrap();
    assert_eq!(windows.len(), 10);
    let mut clamped = 0;
    for row in windows {
        let [start, end] = [0, 1].map(|i| row["window"][i].as_i64().unwrap());
        let found = seasons(
            EphemerisSource::Spk(&spk),
            UtcInstant::from_unix_microseconds(start),
            UtcInstant::from_unix_microseconds(end),
            21_600.0,
            0.001,
        )
        .unwrap();
        let actual: Vec<_> = found
            .iter()
            .map(|e| (e.time.unix_microseconds(), e.kind as u8))
            .collect();
        let expected: Vec<(i64, u8)> = serde_json::from_value(row["events"].clone()).unwrap();
        clamped += expected.iter().filter(|event| event.0 > end).count();
        let expected: Vec<_> = expected
            .into_iter()
            .map(|(time, kind)| (time.clamp(start, end), kind))
            .collect();
        assert_eq!(actual, expected, "{start}..{end}");
    }
    assert_eq!(clamped, 1);
}

#[test]
fn moon_phases_match_reference_2025() {
    let spk = spk();
    let events = moon_phases(
        EphemerisSource::Spk(&spk),
        utc(2025, 1, 1, 0, 0, 0, 0),
        utc(2025, 2, 1, 0, 0, 0, 0),
        21_600.0,
        0.001,
    )
    .unwrap();
    let actual: Vec<_> = events
        .iter()
        .map(|e| (e.time.unix_microseconds(), e.kind as u8))
        .collect();
    let expected: Vec<(i64, u8)> =
        serde_json::from_value(reference_events()["almanac"]["phases"].clone()).unwrap();
    assert_eq!(actual, expected);

    let mut previous =
        moon_phase_deg(EphemerisSource::Spk(&spk), utc(2025, 1, 2, 0, 0, 0, 0)).expect("phase");
    let mut unwrapped = previous;
    for day in 3..29 {
        let phase = moon_phase_deg(EphemerisSource::Spk(&spk), utc(2025, 1, day, 0, 0, 0, 0))
            .expect("phase");
        let mut delta = phase - previous;
        if delta < -180.0 {
            delta += 360.0;
        }
        unwrapped += delta;
        assert!(delta > 0.0, "phase did not advance on January {day}");
        previous = phase;
    }
    assert!(unwrapped > 300.0);
}

#[test]
fn planetary_events_match_reference() {
    // Times, states and elongations of every conjunction and opposition,
    // each elongation evaluated at its event time alone. The Mercury window
    // includes the 2025-02-09 superior conjunction, whose elongation depends
    // on summing the ecliptic rotation's nine terms without compensation.
    let spk = spk();
    let reference = reference_events();
    for (name, planet, start, end) in [
        ("mars", Planet::Mars, (2025, 1, 1), (2025, 2, 1)),
        ("saturn", Planet::Saturn, (2025, 9, 1), (2025, 10, 15)),
        ("venus", Planet::Venus, (2025, 3, 1), (2025, 4, 15)),
        ("mercury", Planet::Mercury, (2025, 1, 1), (2026, 9, 1)),
        ("jupiter", Planet::Jupiter, (2025, 1, 1), (2026, 9, 1)),
        ("uranus", Planet::Uranus, (2025, 1, 1), (2026, 9, 1)),
        ("neptune", Planet::Neptune, (2025, 1, 1), (2026, 9, 1)),
    ] {
        let mut kinds = vec![PlanetaryEventKind::Conjunction];
        if !is_inferior(planet) {
            kinds.push(PlanetaryEventKind::Opposition);
        }
        let mut actual = Vec::new();
        for kind in kinds {
            let events = planetary_events(
                EphemerisSource::Spk(&spk),
                planet,
                kind,
                utc(start.0, start.1, start.2, 0, 0, 0, 0),
                utc(end.0, end.1, end.2, 0, 0, 0, 0),
                21_600.0,
                0.001,
            )
            .unwrap();
            actual.extend(events.iter().map(|e| {
                assert_eq!(e.planet, planet);
                (
                    e.time.unix_microseconds(),
                    e.kind,
                    e.elongation_deg.to_bits(),
                )
            }));
        }
        actual.sort_by_key(|event| event.0);
        // The reference's state is 1 after an opposition and 0 after a
        // conjunction of a superior planet; an inferior planet's state
        // records the side of the Sun it moves to.
        let expected: Vec<(i64, u8, String)> =
            serde_json::from_value(reference["almanac"][name].clone()).unwrap();
        let expected: Vec<_> = expected
            .into_iter()
            .map(|(t, state, bits)| {
                let kind = if state == 1 && !is_inferior(planet) {
                    PlanetaryEventKind::Opposition
                } else {
                    PlanetaryEventKind::Conjunction
                };
                (t, kind, u64::from_str_radix(&bits, 16).unwrap())
            })
            .collect();
        assert!(!expected.is_empty(), "{name}");
        assert_eq!(actual, expected, "{name}");
    }

    let venus_error = planetary_events(
        EphemerisSource::Spk(&spk),
        Planet::Venus,
        PlanetaryEventKind::Opposition,
        utc(2025, 1, 1, 0, 0, 0, 0),
        utc(2025, 12, 31, 0, 0, 0, 0),
        21_600.0,
        0.001,
    )
    .unwrap_err();
    assert_eq!(venus_error, AlmanacError::InferiorPlanetOpposition);
}

#[test]
fn meridian_transits_reproduce_moon_reference() {
    let station = greenwich();
    let start = utc(2024, 4, 23, 0, 0, 0, 0);
    let end = utc(2024, 4, 24, 0, 0, 0, 0);
    let legacy =
        crate::astro::bodies::rise_set::find_moon_transits(&station, start, end, 300.0, 1.0)
            .expect("legacy moon transits");
    let general = meridian_transits(
        EphemerisSource::Analytic,
        TransitBody::Moon,
        &station,
        start,
        end,
        300.0,
        1.0,
    )
    .expect("general moon transits");
    assert_eq!(legacy.len(), general.len());
    for (legacy, general) in legacy.iter().zip(general.iter()) {
        let expected_kind = match legacy.kind {
            crate::astro::bodies::rise_set::MoonTransitKind::Upper => CulminationKind::Upper,
            crate::astro::bodies::rise_set::MoonTransitKind::Lower => CulminationKind::Lower,
        };
        assert_eq!(general.kind, expected_kind);
        assert_within(general.time, legacy.time, 1.0, "Moon transit delegation");
    }

    let sun = meridian_transits(
        EphemerisSource::Analytic,
        TransitBody::Sun,
        &station,
        utc(2025, 3, 20, 0, 0, 0, 0),
        utc(2025, 3, 21, 0, 0, 0, 0),
        300.0,
        1.0,
    )
    .expect("Sun transits");
    assert!(sun.iter().any(|event| {
        event.kind == CulminationKind::Upper
            && (11.5..12.5).contains(
                &((event.time.unix_microseconds()
                    - utc(2025, 3, 20, 0, 0, 0, 0).unix_microseconds()) as f64
                    / 3_600_000_000.0),
            )
    }));
}

fn word(value: &serde_json::Value) -> u64 {
    u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()
}

fn window(row: &serde_json::Value) -> (UtcInstant, UtcInstant, f64, f64) {
    let [start, end] = [0, 1].map(|i| row["window"][i].as_i64().unwrap());
    (
        UtcInstant::from_unix_microseconds(start),
        UtcInstant::from_unix_microseconds(end),
        row["step_seconds"].as_f64().unwrap(),
        row["tolerance_seconds"].as_f64().unwrap(),
    )
}

#[test]
fn lunar_eclipses_match_reference() {
    // Skyfield 1.54's eclipselib.lunar_eclipses with each window's step and
    // tolerance: the kernel's whole span, a year at the 3-day step limit, a
    // fortnight, and windows ending or starting at the March 2025 maximum's
    // UTC microsecond or a minute short of it. Each window pins every
    // maximum of the search, and each eclipse's TT, code, umbral and
    // penumbral magnitudes and the Moon's ecliptic latitude at that TT. The
    // kernel's span holds three total eclipses and one partial one and no
    // penumbral one.
    let spk = spk();
    let reference = reference_events();
    let rows = reference["almanac"]["lunar_eclipses"].as_array().unwrap();
    assert_eq!(rows.len(), 7);
    let codes: Vec<u8> = rows
        .iter()
        .flat_map(|row| assert_lunar_eclipse_row(&spk, row))
        .collect();
    assert!(codes.contains(&1) && codes.contains(&2));
}

/// Check one `lunar_eclipses` fixture row against the search on `spk`,
/// returning the eclipse codes.
fn assert_lunar_eclipse_row(spk: &Spk, row: &serde_json::Value) -> Vec<u8> {
    let (start, end, step, tolerance) = window(row);
    let label = format!("{:?}", row["window"]);
    let maxima: Vec<_> = eclipse::lunar_eclipse_maxima(spk, start, end, step, tolerance)
        .unwrap()
        .into_iter()
        .map(|(tt, angle)| [tt.to_bits(), angle.to_bits()])
        .collect();
    let expected: Vec<_> = row["maxima"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| [word(&pair[0]), word(&pair[1])])
        .collect();
    assert_eq!(maxima, expected, "{label}");

    let expected = row["eclipses"].as_array().unwrap();
    let eclipses = eclipse::reference_lunar_eclipses(spk, start, end, step, tolerance).unwrap();
    let events = lunar_events(spk, start, end, step, tolerance).unwrap();
    assert_eq!(eclipses.len(), expected.len(), "{label}");
    assert_eq!(events.len(), expected.len(), "{label}");
    let mut codes = Vec::new();
    for ((eclipse, event), row) in eclipses.iter().zip(&events).zip(expected) {
        let code = row[2].as_u64().unwrap() as u8;
        let (umbral, penumbral) = (word(&row[3]), word(&row[4]));
        assert_eq!(
            (
                eclipse.tt.to_bits(),
                eclipse.code,
                eclipse.umbral_magnitude.to_bits(),
                eclipse.penumbral_magnitude.to_bits(),
            ),
            (word(&row[1]), code, umbral, penumbral),
            "{label}"
        );
        let time = row[0]
            .as_i64()
            .unwrap()
            .clamp(start.unix_microseconds(), end.unix_microseconds());
        assert_eq!(
            (
                event.time_maximum.unix_microseconds(),
                event.kind,
                event.magnitude.to_bits(),
                event.moon_latitude_deg.to_bits(),
                event.gamma,
            ),
            (
                time,
                lunar_kind(code),
                if code == 0 { penumbral } else { umbral },
                word(&row[5]),
                0.0,
            ),
            "{label}"
        );
        codes.push(code);
    }
    codes
}

fn lunar_kind(code: u8) -> EclipseKind {
    [
        EclipseKind::LunarPenumbral,
        EclipseKind::LunarPartial,
        EclipseKind::LunarTotal,
    ][usize::from(code)]
}

/// The lunar eclipses `lunar_solar_eclipses` reports from `spk`.
fn lunar_events(
    spk: &Spk,
    start: UtcInstant,
    end: UtcInstant,
    step: f64,
    tolerance: f64,
) -> Result<Vec<EclipseEvent>, AlmanacError> {
    Ok(
        lunar_solar_eclipses(EphemerisSource::Spk(spk), start, end, step, tolerance)?
            .into_iter()
            .filter(|event| {
                matches!(
                    event.kind,
                    EclipseKind::LunarPenumbral
                        | EclipseKind::LunarPartial
                        | EclipseKind::LunarTotal
                )
            })
            .collect(),
    )
}

#[test]
fn lunar_eclipses_beside_the_kernel_coverage_ends() {
    // The committed kernel's Moon and Earth records start at TDB 2024-11-30,
    // and jplephem reads their last record up to 2026-10-07, one interval
    // past its end. At a 3-day step the sample one step before a window from
    // 2024-12-02, and the one after a window to 2026-10-06, fall outside
    // that span, where Skyfield's jplephem raises. That sample is left out
    // and every other sample stays on Skyfield's grid. No reference
    // reaches these bits, so they are a regression lock. Each window is also
    // checked against the reference search at a 6-hour step over the
    // kernel's span (2024-12-02 to 2026-09-29): both searches stop with the
    // samples either side of each maximum within their one-second tolerance
    // of it, so the maxima agree within two seconds, and the eclipses have
    // the same codes.
    let spk = spk();
    let reference = reference_events();
    let span = &reference["almanac"]["lunar_eclipses"][0];
    assert_eq!(span["step_seconds"].as_f64(), Some(21_600.0));
    let span_maxima: Vec<f64> = span["maxima"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| f64::from_bits(word(&pair[0])))
        .collect();
    let span_eclipses: Vec<(f64, u8)> = span["eclipses"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                f64::from_bits(word(&row[1])),
                row[2].as_u64().unwrap() as u8,
            )
        })
        .collect();
    let bound = 2.0 / 86_400.0;
    let (start, end) = (utc(2024, 12, 2, 0, 0, 0, 0), utc(2026, 9, 29, 0, 0, 0, 0));
    let late = (utc(2026, 8, 1, 0, 0, 0, 0), utc(2026, 10, 6, 0, 0, 0, 0));
    // The Moon segment's records: jplephem reads TDB seconds past J2000 from
    // INIT up to one interval past the last of its N records. TT and TDB
    // differ by under 2 ms, far inside the margins of these samples.
    let (init, interval, records) = (786_196_800.0, 345_600.0, 168.0);
    let moon = spk
        .segments()
        .iter()
        .find(|segment| (segment.center, segment.target) == (3, 301))
        .unwrap();
    let directory = [0, 1, 3].map(|i| {
        let address = moon.end_address as usize - 3 + i;
        daf_word(
            include_bytes!("../../../tests/fixtures/almanac/almanac_de421.spk"),
            address,
        )
    });
    assert_eq!(directory, [init, interval, records]);
    let exterior = |start: UtcInstant, end: UtcInstant| {
        let (start, end) = (start.event_tt(), end.event_tt());
        let real_step = (end - start) / (((end - start) / 3.0) as u64 + 3) as f64;
        [start - real_step, end + real_step].map(|tt| (tt - 2_451_545.0) * 86_400.0)
    };
    assert!(exterior(start, end)[0] < init - 60_000.0);
    assert!(exterior(late.0, late.1)[1] > init + (records + 1.0) * interval + 60_000.0);
    let mut locked = Vec::new();
    for (start, end) in [(start, end), late] {
        let maxima = eclipse::lunar_eclipse_maxima(&spk, start, end, 259_200.0, 1.0).unwrap();
        let near: Vec<f64> = span_maxima
            .iter()
            .copied()
            .filter(|&tt| tt >= start.event_tt() && tt <= end.event_tt())
            .collect();
        assert_eq!(maxima.len(), near.len());
        for (&(tt, _), reference) in maxima.iter().zip(&near) {
            assert!((tt - reference).abs() <= bound, "{tt} {reference}");
        }
        for eclipse in eclipse::reference_lunar_eclipses(&spk, start, end, 259_200.0, 1.0).unwrap()
        {
            let (tt, code) = span_eclipses
                .iter()
                .copied()
                .find(|&(tt, _)| (tt - eclipse.tt).abs() <= bound)
                .unwrap();
            assert_eq!(eclipse.code, code, "{tt}");
            locked.push([
                eclipse.tt.to_bits(),
                u64::from(eclipse.code),
                eclipse.umbral_magnitude.to_bits(),
                eclipse.penumbral_magnitude.to_bits(),
            ]);
        }
    }
    assert_eq!(
        locked,
        [
            [
                0x4142c6266553530e,
                2,
                0x3ff2df0f6f04e269,
                0x400217c9be3b2ef1
            ],
            [
                0x4142c67f21269472,
                2,
                0x3ff5ce4a9d7df57b,
                0x4002c48a4c8588a5
            ],
            [
                0x4142c6d77dc391ba,
                2,
                0x3ff26448c284df90,
                0x4001782e9e48b74f
            ],
            [
                0x4142c7305694fc2a,
                1,
                0x3fedb771eac1af38,
                0x3fff6d9e5b0f9c74
            ],
            [
                0x4142c7305694ece4,
                1,
                0x3fedb770cb1e809b,
                0x3fff6d9dcfd76b77
            ],
        ]
    );

    // The public search over the first window, which 4.3.0 also answers.
    let events = lunar_events(&spk, start, end, 259_200.0, 1.0).unwrap();
    assert_eq!(events.len(), 4);
    for (event, locked) in events.iter().zip(&locked) {
        assert_eq!(
            event.time_maximum,
            EventTime::new(f64::from_bits(locked[0])).utc()
        );
        assert_eq!(event.kind, lunar_kind(locked[1] as u8));
        assert_eq!(event.magnitude.to_bits(), locked[2]);
    }

    // A window that itself leaves the kernel's records is refused.
    let early = utc(2024, 11, 29, 0, 0, 0, 0);
    assert!(matches!(
        eclipse::lunar_eclipse_maxima(&spk, early, end, 259_200.0, 1.0),
        Err(AlmanacError::Spk(_))
    ));
    assert!(matches!(
        lunar_solar_eclipses(EphemerisSource::Spk(&spk), early, end, 259_200.0, 1.0),
        Err(AlmanacError::Spk(_))
    ));
}

/// Little-endian DAF word `address`, counted from one.
fn daf_word(bytes: &[u8], address: usize) -> f64 {
    f64::from_le_bytes(bytes[(address - 1) * 8..address * 8].try_into().unwrap())
}

/// Byte offset of summary `index` in the committed kernel's one summary
/// record, the third record.
fn summary_offset(index: usize) -> usize {
    2 * 1024 + 24 + 40 * index
}

fn write_summary(bytes: &mut [u8], index: usize, start_et: f64, stop_et: f64, ints: [i32; 6]) {
    let offset = summary_offset(index);
    bytes[offset..offset + 8].copy_from_slice(&start_et.to_le_bytes());
    bytes[offset + 8..offset + 16].copy_from_slice(&stop_et.to_le_bytes());
    for (i, value) in ints.into_iter().enumerate() {
        let at = offset + 16 + 4 * i;
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
}

/// The committed kernel with each of the four segments `lunar_eclipses`
/// reads cut at TDB 2026-01-16, a record boundary of both record lengths,
/// as DE441 cuts each body pair in 1969: the earlier records keep the
/// segment's place, and the later ones follow every other segment.
fn split_kernel() -> Vec<u8> {
    let original = spk();
    let mut bytes = include_bytes!("../../../tests/fixtures/almanac/almanac_de421.spk").to_vec();
    assert_eq!(&bytes[88..96], b"LTL-IEEE");
    let free = i32::from_le_bytes(bytes[84..88].try_into().unwrap()) as usize;
    assert_eq!(bytes.len(), (free - 1) * 8);
    let split_et = (2_461_056.5 - 2_451_545.0) * 86_400.0;
    let mut count = original.segments().len();
    assert_eq!(daf_word(&bytes, 259), count as f64);
    for (index, segment) in original.segments().iter().enumerate() {
        if !matches!(
            (segment.center, segment.target),
            (0, 10) | (0, 3) | (3, 399) | (3, 301)
        ) {
            continue;
        }
        let first = segment.start_address as usize;
        let directory = segment.end_address as usize - 3;
        let [init, length, size, records] = [0, 1, 2, 3].map(|i| daf_word(&bytes, directory + i));
        let cut = ((split_et - init) / length).ceil();
        assert_eq!(init + cut * length, split_et);
        let (size, cut, records) = (size as usize, cut as usize, records as usize);
        let mut halves = Vec::new();
        for (range, init) in [(0..cut, init), (cut..records, split_et)] {
            let address = bytes.len() / 8 + 1;
            let data = (first - 1 + range.start * size) * 8..(first - 1 + range.end * size) * 8;
            bytes.extend_from_within(data);
            for word in [init, length, size as f64, range.len() as f64] {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            halves.push([address as i32, (bytes.len() / 8) as i32]);
        }
        let ints = |[start, end]: [i32; 2]| {
            [
                segment.target,
                segment.center,
                segment.frame,
                segment.data_type,
                start,
                end,
            ]
        };
        write_summary(
            &mut bytes,
            index,
            segment.start_et,
            split_et,
            ints(halves[0]),
        );
        write_summary(
            &mut bytes,
            count,
            split_et,
            segment.stop_et,
            ints(halves[1]),
        );
        let names = 3 * 1024;
        bytes.copy_within(
            names + 40 * index..names + 40 * index + 40,
            names + 40 * count,
        );
        count += 1;
    }
    assert_eq!(count, 15);
    bytes[2048 + 16..2048 + 24].copy_from_slice(&(count as f64).to_le_bytes());
    let free = (bytes.len() / 8 + 1) as i32;
    bytes[84..88].copy_from_slice(&free.to_le_bytes());
    bytes
}

#[test]
fn lunar_eclipses_read_a_body_pair_cut_into_segments() {
    // Skyfield's eclipselib reads the last segment the kernel holds for each
    // body pair, which raises before 2026-01-16 in the cut kernel. The
    // segment holding the earlier records keeps their offsets, so every
    // reference window that ends before the cut gives the reference's bits
    // through it.
    let bytes = split_kernel();
    let spk = Spk::from_bytes(&bytes).unwrap();
    let last = spk.segments().last().unwrap();
    assert_eq!((last.center, last.target), (3, 399));
    let reference = reference_events();
    let rows = reference["almanac"]["lunar_eclipses"].as_array().unwrap();
    let cut = utc(2026, 1, 15, 0, 0, 0, 0);
    let mut checked = 0;
    for row in rows {
        let (start, end, step, tolerance) = window(row);
        if offset_instant(end, step) < cut {
            assert_lunar_eclipse_row(&spk, row);
            checked += 1;
        } else {
            // The kernel's span reads both halves of each pair.
            let events = lunar_events(&spk, start, end, step, tolerance).unwrap();
            let codes: Vec<_> = row["eclipses"]
                .as_array()
                .unwrap()
                .iter()
                .map(|eclipse| lunar_kind(eclipse[2].as_u64().unwrap() as u8))
                .collect();
            assert_eq!(events.iter().map(|e| e.kind).collect::<Vec<_>>(), codes);
        }
    }
    assert_eq!(checked, 6);
}

#[test]
fn lunar_eclipse_segments_in_another_frame_are_rotated() {
    // With the Earth's segment declared in ECLIPJ2000, Skyfield's eclipselib
    // would read its ecliptic coordinates as equatorial ones. The state of
    // that pair is instead composed and rotated into J2000 as
    // `spk_state_in_frame` gives it, and the eclipse search reads it.
    let mut bytes = include_bytes!("../../../tests/fixtures/almanac/almanac_de421.spk").to_vec();
    let index = spk()
        .segments()
        .iter()
        .position(|segment| (segment.center, segment.target) == (3, 399))
        .unwrap();
    let frame = summary_offset(index) + 16 + 8;
    bytes[frame..frame + 4].copy_from_slice(&17_i32.to_le_bytes());
    let spk = Spk::from_bytes(&bytes).unwrap();
    let (whole, fraction) = (2_460_925.5, 0.75);
    let et = (whole - 2_451_545.0) * 86_400.0 + fraction * 86_400.0;
    let (position, velocity) = spk.segment_state_km(3, 399, whole, fraction).unwrap();
    let state = spk.spk_state_in_frame(399, 3, et, 1).unwrap();
    assert_eq!(
        position.map(f64::to_bits),
        state.position_km.map(f64::to_bits)
    );
    assert_eq!(
        velocity.map(f64::to_bits),
        state.velocity_km_s.map(|v| (v * 86_400.0).to_bits())
    );
    let (start, end) = (utc(2025, 9, 1, 0, 0, 0, 0), utc(2025, 9, 14, 0, 0, 0, 0));
    assert_eq!(
        lunar_events(&spk, start, end, 3_600.0, 1.0).unwrap().len(),
        1
    );
}

#[test]
fn maxima_search_reports_flat_tops_as_the_reference_does() {
    // Skyfield 1.54's searchlib.find_maxima, step_days 0.7 and its default
    // one-second tolerance and twelve-point brackets, on a function exact in
    // binary64 whose two flat tops each span a day: each maximum is the
    // midpoint of the samples either side of its flat top.
    let hump = |tt: f64, centre: f64| -((tt - centre).abs() * 2.0).floor();
    let found: Vec<_> = crate::astro::events::discrete::find_maxima(
        2_460_700.0,
        2_460_720.0,
        0.7,
        1.0 / 86_400.0,
        12,
        |_| Ok(true),
        |tt| {
            let (first, second) = (hump(tt, 2_460_705.3), hump(tt, 2_460_712.6) - 1.0);
            // NumPy's `maximum`.
            Ok::<_, core::convert::Infallible>(if first >= second { first } else { second })
        },
    )
    .unwrap()
    .into_iter()
    .map(|(tt, value)| [tt.to_bits(), value.to_bits()])
    .collect();
    let expected: Vec<_> = reference_events()["almanac"]["find_maxima_plateaus"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| [word(&pair[0]), word(&pair[1])])
        .collect();
    assert_eq!(found.len(), 2);
    assert_eq!(found, expected);
}

#[test]
fn maxima_search_finds_a_crest_beside_a_left_out_sample() {
    // With both samples beyond the window left out, a maximum between a
    // window end and the second sample in from it has no bracket and is
    // found by golden-section search. -(tt - c)^2 peaks exactly at c, and a
    // golden-section interval always holds the peak of a function with one
    // maximum in it, so the reported time lies within the one-second
    // tolerance of c. Where c lies just outside the window nothing is
    // reported, as with every sample kept. A peak inside the grid gives the
    // same bits either way.
    let (start, end, step, epsilon) = (2_460_700.0, 2_460_730.0, 3.0, 1.0 / 86_400.0);
    let search = |centre: f64, kept: bool| {
        crate::astro::events::discrete::find_maxima(
            start,
            end,
            step,
            epsilon,
            4,
            |tt| Ok::<_, core::convert::Infallible>(kept || (start..=end).contains(&tt)),
            |tt| Ok(-((tt - centre) * (tt - centre))),
        )
        .unwrap()
    };
    for centre in [start + 1.0, end - 1.0, start + 0.01, end - 0.01] {
        let [(time, value)] = search(centre, false)[..] else {
            panic!("{centre}");
        };
        assert!((time - centre).abs() <= epsilon, "{time} {centre}");
        assert_eq!(
            value.to_bits(),
            (-((time - centre) * (time - centre))).to_bits()
        );
        let [(reference, _)] = search(centre, true)[..] else {
            panic!("{centre}");
        };
        assert!(
            (reference - centre).abs() <= epsilon,
            "{reference} {centre}"
        );
    }
    for centre in [start - 0.5, end + 0.5] {
        assert!(search(centre, false).is_empty());
        assert!(search(centre, true).is_empty());
    }
    let centre = start + 15.0;
    let bits = |maxima: Vec<(f64, f64)>| -> Vec<_> {
        maxima
            .into_iter()
            .map(|(tt, value)| [tt.to_bits(), value.to_bits()])
            .collect()
    };
    assert_eq!(bits(search(centre, false)), bits(search(centre, true)));
    assert_eq!(search(centre, true).len(), 1);
}

#[test]
fn meridian_transits_match_reference() {
    // Skyfield 1.54's almanac.meridian_transits searched with find_discrete
    // at each window's step and tolerance, from five stations across both
    // hemispheres, the Arctic and Antarctic and 4.2 km up, for the Sun, the
    // Moon and four planets, with UT1 from the embedded table's rows. Each
    // transit pins its TT, its kind and the altaz() altitude at that TT.
    let spk = spk();
    let reference = reference_events();
    let rows = reference["almanac"]["meridian_transits"]
        .as_array()
        .unwrap();
    assert_eq!(rows.len(), 16);
    let mut count = 0;
    for row in rows {
        let (start, end, step, tolerance) = window(row);
        let coordinates = &row["coordinates"];
        let station = GeodeticStationKm {
            latitude_deg: coordinates["latitude_deg"].as_f64().unwrap(),
            longitude_deg: coordinates["longitude_deg"].as_f64().unwrap(),
            altitude_km: coordinates["altitude_km"].as_f64().unwrap(),
        };
        let body = match row["target"].as_i64().unwrap() {
            10 => TransitBody::Sun,
            301 => TransitBody::Moon,
            2 => TransitBody::Planet(Planet::Venus),
            4 => TransitBody::Planet(Planet::Mars),
            5 => TransitBody::Planet(Planet::Jupiter),
            6 => TransitBody::Planet(Planet::Saturn),
            other => panic!("target {other}"),
        };
        let label = format!("{} {}", row["station"], row["target"]);
        let gate = crate::astro::frames::transforms::Ut1Gate::new(
            crate::astro::time::ValidityMode::Strict,
        );
        let found = transits::reference_transits(
            &spk,
            transit_body_naif(body),
            &station,
            start,
            end,
            (step, tolerance),
            &gate,
        )
        .unwrap();
        let events = meridian_transits(
            EphemerisSource::Spk(&spk),
            body,
            &station,
            start,
            end,
            step,
            tolerance,
        )
        .unwrap();
        assert_eq!(
            events,
            found.iter().map(|&(_, event)| event).collect::<Vec<_>>(),
            "{label}"
        );
        let expected = row["events"].as_array().unwrap();
        assert_eq!(found.len(), expected.len(), "{label}");
        for ((tt, event), row) in found.iter().zip(expected) {
            let kind = if row[2].as_u64() == Some(1) {
                CulminationKind::Upper
            } else {
                CulminationKind::Lower
            };
            let time = row[0]
                .as_i64()
                .unwrap()
                .clamp(start.unix_microseconds(), end.unix_microseconds());
            assert_eq!(
                (
                    tt.to_bits(),
                    event.time.unix_microseconds(),
                    event.kind,
                    event.altitude_deg.to_bits(),
                ),
                (word(&row[1]), time, kind, word(&row[3])),
                "{label}"
            );
        }
        count += expected.len();
    }
    assert_eq!(count, 74);
}

#[test]
fn solar_eclipses_detect_and_classify() {
    // Skyfield has no solar eclipse search; these check this crate's search
    // against the published 2026-08-12 total eclipse.
    let spk = spk();
    let solar = lunar_solar_eclipses(
        EphemerisSource::Spk(&spk),
        utc(2026, 8, 12, 0, 0, 0, 0),
        utc(2026, 8, 13, 0, 0, 0, 0),
        21_600.0,
        1.0,
    )
    .expect("solar eclipse");
    let solar = solar
        .iter()
        .find(|event| event.kind == EclipseKind::SolarTotal)
        .expect("total solar eclipse");
    assert_within(
        solar.time_maximum,
        utc(2026, 8, 12, 17, 46, 0, 0),
        5.0 * 60.0,
        "total solar eclipse",
    );
    assert!(
        (1.0..=1.08).contains(&solar.magnitude),
        "solar magnitude {}",
        solar.magnitude
    );
    assert!(
        (solar.gamma - 0.8978).abs() < 0.02,
        "solar gamma {}",
        solar.gamma
    );
    assert!(!solar.uncertain, "solar event should not be uncertain");

    let none = lunar_solar_eclipses(
        EphemerisSource::Spk(&spk),
        utc(2025, 2, 1, 0, 0, 0, 0),
        utc(2025, 2, 3, 0, 0, 0, 0),
        21_600.0,
        1.0,
    )
    .expect("control window");
    assert!(none.is_empty());
}

#[test]
fn analytic_almanac_model_accuracy() {
    let reference = reference_events();
    let de421 = |series: &str, state: u8| {
        reference["almanac"][series]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row[1].as_u64() == Some(u64::from(state)))
            .map(|row| UtcInstant::from_unix_microseconds(row[0].as_i64().unwrap()))
            .unwrap()
    };
    // The analytic series and DE421 are different ephemeris models.
    // The DE421 event times are pinned in seasons_match_reference_2025 and
    // moon_phases_match_reference_2025.
    const MODEL_ACCURACY_SECONDS: f64 = 15.0 * 60.0;
    let season = seasons(
        EphemerisSource::Analytic,
        utc(2025, 3, 1, 0, 0, 0, 0),
        utc(2025, 4, 1, 0, 0, 0, 0),
        21_600.0,
        1.0,
    )
    .expect("analytic season");
    assert_eq!(season.len(), 1);
    assert_within(
        season[0].time,
        de421("seasons", SeasonKind::MarchEquinox as u8),
        MODEL_ACCURACY_SECONDS,
        "analytic season model accuracy",
    );

    let phases = moon_phases(
        EphemerisSource::Analytic,
        utc(2025, 1, 10, 0, 0, 0, 0),
        utc(2025, 1, 31, 0, 0, 0, 0),
        21_600.0,
        1.0,
    )
    .expect("analytic phases");
    assert!(phases.iter().any(|event| {
        event.kind == MoonPhaseKind::Full
            && seconds_between_abs(event.time, de421("phases", MoonPhaseKind::Full as u8))
                <= MODEL_ACCURACY_SECONDS
    }));
    assert!(phases.iter().any(|event| {
        event.kind == MoonPhaseKind::New
            && seconds_between_abs(event.time, de421("phases", MoonPhaseKind::New as u8))
                <= MODEL_ACCURACY_SECONDS
    }));

    let lunar = lunar_solar_eclipses(
        EphemerisSource::Analytic,
        utc(2025, 3, 14, 0, 0, 0, 0),
        utc(2025, 3, 15, 0, 0, 0, 0),
        21_600.0,
        1.0,
    )
    .expect("analytic eclipse");
    assert!(lunar
        .iter()
        .any(|event| event.kind == EclipseKind::LunarTotal));

    let error = planetary_events(
        EphemerisSource::Analytic,
        Planet::Mars,
        PlanetaryEventKind::Opposition,
        utc(2025, 1, 1, 0, 0, 0, 0),
        utc(2025, 2, 1, 0, 0, 0, 0),
        21_600.0,
        1.0,
    )
    .expect_err("analytic planet event must fail");
    assert_eq!(error, AlmanacError::EphemerisRequired);
}

#[test]
fn finder_edge_cases() {
    let spk = spk();
    let empty = seasons(
        EphemerisSource::Spk(&spk),
        utc(2025, 1, 1, 0, 0, 0, 0),
        utc(2025, 1, 10, 0, 0, 0, 0),
        21_600.0,
        1.0,
    )
    .expect("event-free window");
    assert!(empty.is_empty());

    // Inverted windows report the analytic search's window error, and
    // zero-length windows hold no event.
    let (later, earlier) = (utc(2025, 3, 20, 9, 1, 0, 0), utc(2025, 3, 20, 9, 0, 0, 0));
    let inverted = seasons(EphemerisSource::Spk(&spk), later, earlier, 21_600.0, 1.0)
        .expect_err("inverted window");
    assert!(matches!(inverted, AlmanacError::Finder(_)));
    assert_eq!(
        Err(inverted.clone()),
        seasons(EphemerisSource::Analytic, later, earlier, 21_600.0, 1.0)
    );
    assert_eq!(
        Err(inverted.clone()),
        moon_phases(EphemerisSource::Spk(&spk), later, earlier, 21_600.0, 1.0)
    );
    assert_eq!(
        Err(inverted.clone()),
        moon_phases(EphemerisSource::Analytic, later, earlier, 21_600.0, 1.0)
    );
    assert_eq!(
        Err(inverted),
        planetary_events(
            EphemerisSource::Spk(&spk),
            Planet::Mars,
            PlanetaryEventKind::Conjunction,
            later,
            earlier,
            21_600.0,
            1.0,
        )
    );
    for instant in [later, earlier] {
        let source = EphemerisSource::Spk(&spk);
        assert_eq!(
            seasons(source, instant, instant, 21_600.0, 1.0),
            Ok(Vec::new())
        );
        assert_eq!(
            moon_phases(source, instant, instant, 21_600.0, 1.0),
            Ok(Vec::new())
        );
        for kind in [
            PlanetaryEventKind::Conjunction,
            PlanetaryEventKind::Opposition,
        ] {
            assert_eq!(
                planetary_events(source, Planet::Mars, kind, instant, instant, 21_600.0, 1.0),
                Ok(Vec::new())
            );
        }
    }

    let invalid = seasons(
        EphemerisSource::Spk(&spk),
        utc(2025, 1, 1, 0, 0, 0, 0),
        utc(2025, 1, 2, 0, 0, 0, 0),
        f64::NAN,
        1.0,
    )
    .expect_err("non-finite step");
    assert!(matches!(invalid, AlmanacError::InvalidInput { .. }));

    let spk_error = seasons(
        EphemerisSource::Spk(&spk),
        utc(2027, 1, 1, 0, 0, 0, 0),
        utc(2027, 1, 10, 0, 0, 0, 0),
        21_600.0,
        1.0,
    )
    .expect_err("SPK coverage error");
    assert!(matches!(spk_error, AlmanacError::Spk(_)));

    let eclipse_error = lunar_solar_eclipses(
        EphemerisSource::Spk(&spk),
        utc(2027, 1, 1, 0, 0, 0, 0),
        utc(2027, 1, 10, 0, 0, 0, 0),
        21_600.0,
        1.0,
    )
    .expect_err("SPK coverage error through eclipse path");
    assert!(matches!(eclipse_error, AlmanacError::Spk(_)));
}

#[test]
fn meridian_transits_after_the_ut1_table_are_refused_or_reported() {
    use crate::astro::time::{DegradeReason, ValidityMode};

    let start = utc(2027, 9, 1, 0, 0, 0, 0);
    let end = utc(2027, 9, 2, 0, 0, 0, 0);
    let strict = meridian_transits(
        EphemerisSource::Analytic,
        TransitBody::Moon,
        &greenwich(),
        start,
        end,
        600.0,
        1.0,
    );
    assert!(
        matches!(
            strict,
            Err(AlmanacError::Ut1OutsideCoverage(
                DegradeReason::AfterCoverage
            ))
        ),
        "{strict:?}"
    );

    let permissive = meridian_transits_with_validity(
        EphemerisSource::Analytic,
        TransitBody::Moon,
        &greenwich(),
        start,
        end,
        600.0,
        1.0,
        ValidityMode::Permissive,
    )
    .expect("permissive transits");
    assert_eq!(permissive.degraded, Some(DegradeReason::AfterCoverage));
    assert!(
        !permissive.value.is_empty(),
        "the Moon crosses the meridian in a day"
    );

    // A window from inside the table to past its end is refused rather than
    // returning the transits before the edge.
    let straddle = meridian_transits(
        EphemerisSource::Analytic,
        TransitBody::Moon,
        &greenwich(),
        utc(2027, 7, 1, 0, 0, 0, 0),
        utc(2027, 7, 6, 0, 0, 0, 0),
        600.0,
        1.0,
    );
    assert!(
        matches!(
            straddle,
            Err(AlmanacError::Ut1OutsideCoverage(
                DegradeReason::AfterCoverage
            ))
        ),
        "{straddle:?}"
    );
}

#[test]
fn almanac_rejects_invalid_instants_and_window_endpoints() {
    use crate::astro::time::ValidityMode;

    let kernel = spk();
    let source = EphemerisSource::Analytic;
    let station = greenwich();
    let valid = utc(2024, 4, 1, 0, 0, 0, 0);
    let error = AlmanacError::InvalidInput {
        field: "datetime",
        reason: "invalid UTC instant",
    };
    for micros in [i64::MIN, i64::MAX] {
        let invalid = UtcInstant::from_unix_microseconds(micros);
        assert_eq!(
            body_ecliptic(source, NAIF_MOON, invalid).unwrap_err(),
            error
        );
        assert_eq!(apparent_km(source, NAIF_MOON, invalid).unwrap_err(), error);
        assert_eq!(moon_phase_deg(source, invalid).unwrap_err(), error);
        for (start, end) in [(invalid, valid), (valid, invalid)] {
            assert_eq!(seasons(source, start, end, 600.0, 1.0).unwrap_err(), error);
            assert_eq!(
                moon_phases(source, start, end, 600.0, 1.0).unwrap_err(),
                error
            );
            assert_eq!(
                lunar_solar_eclipses(source, start, end, 600.0, 1.0).unwrap_err(),
                error
            );
            assert_eq!(
                planetary_events(
                    EphemerisSource::Spk(&kernel),
                    Planet::Mars,
                    PlanetaryEventKind::Conjunction,
                    start,
                    end,
                    600.0,
                    1.0
                )
                .unwrap_err(),
                error
            );
            assert_eq!(
                meridian_transits(source, TransitBody::Moon, &station, start, end, 600.0, 1.0)
                    .unwrap_err(),
                error
            );
            for mode in [ValidityMode::Strict, ValidityMode::Permissive] {
                assert_eq!(
                    meridian_transits_with_validity(
                        source,
                        TransitBody::Moon,
                        &station,
                        start,
                        end,
                        600.0,
                        1.0,
                        mode
                    )
                    .unwrap_err(),
                    error
                );
            }
        }
    }
}

#[test]
fn offsets_saturate_at_timestamp_limits() {
    for (micros, offset) in [(i64::MIN, -1.0), (i64::MAX, 1.0)] {
        let instant = UtcInstant::from_unix_microseconds(micros);
        assert_eq!(offset_instant(instant, offset), instant);
    }
}

#[test]
fn split_jd_helpers_reject_carry_loss_and_preserve_tt_tdb_order() {
    // At 1.0e16 (ULP = 2.0), a -1 day carry is silently lost without exactness
    // checks; both checked_normalize_jd_split and offset_jd_split_seconds must
    // reject it rather than shifting forward by +1 day or +18 hours.
    assert!(matches!(
        checked_normalize_jd_split(1.0e16, -0.5, "start"),
        Err(AlmanacError::InvalidInput {
            field: "start",
            reason: "out of range",
        })
    ));
    assert!(matches!(
        checked_normalize_jd_split(1.0e16, 0.0, "start"),
        Err(AlmanacError::InvalidInput {
            field: "start",
            reason: "out of range",
        })
    ));
    let at_1e16 = JulianDateSplit {
        jd_whole: 1.0e16,
        fraction: 0.0,
    };
    assert!(matches!(
        offset_jd_split_seconds(at_1e16, -21_600.0),
        Err(AlmanacError::InvalidInput {
            field: "time_window",
            reason: "out of range",
        })
    ));

    // TT <-> TDB conversions reject overflow and carry-loss inputs.
    let at_max = JulianDateSplit {
        jd_whole: f64::MAX,
        fraction: 0.0,
    };
    assert!(matches!(
        tt_split_to_tdb_split(at_max, "start"),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        tdb_split_to_tt_split(at_max, "start"),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        tdb_split_to_tt_split(at_1e16, "start"),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));

    // Across the validated domain [-1.0e9, 1.0e9], TT <-> TDB is strictly
    // order-preserving and accurately invertible.
    for jd in [
        -1.0e9,
        -105_000.0,
        0.0,
        816_719.0,
        2_451_545.0,
        2_460_676.0,
        9.999e8,
    ] {
        let a = validate_jd_split(JulianDateSplit::new(jd, 0.25).unwrap(), "a").unwrap();
        let b = validate_jd_split(JulianDateSplit::new(jd, 0.75).unwrap(), "b").unwrap();
        let a_tdb = tt_split_to_tdb_split(a, "a").unwrap();
        let b_tdb = tt_split_to_tdb_split(b, "b").unwrap();
        assert_eq!(cmp_jd_split(a_tdb, b_tdb), Ordering::Less);
        let a_back = tdb_split_to_tt_split(a_tdb, "a").unwrap();
        let diff_s = jd_split_seconds_between(a, a_back).unwrap().abs();
        assert!(
            diff_s < 1.0e-9,
            "TT<->TDB inversion error {diff_s} s at {jd}"
        );
    }

    // discrete::find_tt rejects reversed TT endpoints and probes the evaluator
    // when a positive window collapses to start_tt == end_tt in binary64.
    assert!(matches!(
        discrete::find_tt(100.0, 90.0, 3600.0, 1.0, |_| Ok(0usize)),
        Err(AlmanacError::Finder(_))
    ));
    assert!(matches!(
        discrete::find_tt(100.0, 100.0, 3600.0, 1.0, |_| -> Result<usize, _> {
            Err(AlmanacError::EphemerisRequired)
        }),
        Err(AlmanacError::EphemerisRequired)
    ));
}
