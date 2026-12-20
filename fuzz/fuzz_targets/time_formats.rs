#![no_main]

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;
use sidereon_core::astro::time::{
    decode_ccsds_cds, decode_ccsds_cuc, encode_ccsds_cds, encode_ccsds_cuc, CcsdsCucPField,
    CdsDayWidth, CdsEpoch, CdsSubmillisResolution, CucEpoch, GpsCoordDays, GpsCoordSeconds,
    Instant, Iso8601DateFormat, Iso8601DateTime, Iso8601FormatOptions, Iso8601Options,
    Iso8601Precision, Iso8601Separator, Iso8601UtcSuffix, JulianDateSplit, ModifiedJulianDateSplit,
    TimeScale, CCSDS_AGENCY_1950_EPOCH_MJD,
};

const ALL_SCALES: [TimeScale; 11] = [
    TimeScale::Utc,
    TimeScale::Tai,
    TimeScale::Tt,
    TimeScale::Tcg,
    TimeScale::Tdb,
    TimeScale::Tcb,
    TimeScale::Gpst,
    TimeScale::Gst,
    TimeScale::Bdt,
    TimeScale::Glonasst,
    TimeScale::Qzsst,
];

fn pick_scale(idx: u8) -> TimeScale {
    ALL_SCALES[usize::from(idx) % ALL_SCALES.len()]
}

#[derive(Debug, Arbitrary)]
struct FuzzInput {
    scale_idx: u8,
    allow_24_hour: bool,
    require_utc_designator: bool,
    allow_space_separator: bool,
    allow_ordinal_date: bool,
    allow_lowercase: bool,
    ordinal_out: bool,
    space_out: bool,
    omit_utc_suffix: bool,
    fixed_digits: u8,
    implicit_cds_p: Option<u8>,
    agency_mjd: Option<i32>,
    cuc_agency_scale_idx: u8,
    cuc_coarse: u8,
    cuc_fine: u8,
    day_width_24: bool,
    submillis_sel: u8,
    jd_whole: f64,
    jd_fraction: f64,
    nanos: i128,
    gps_seconds: f64,
    text: String,
    raw_bytes: Vec<u8>,
}

fuzz_target!(|data: &[u8]| {
    // 1. Direct raw-byte / raw-UTF-8 probing for both parsers.
    if let Ok(raw_str) = core::str::from_utf8(data) {
        let default_opts = Iso8601Options::default();
        for scale in [TimeScale::Utc, TimeScale::Tai, TimeScale::Glonasst] {
            let _ = Iso8601DateTime::parse(raw_str, scale, default_opts);
            if let Ok(inst) = Instant::parse_iso8601(raw_str, scale, default_opts) {
                let written = inst
                    .to_iso8601_full_precision()
                    .expect("parsed ISO 8601 instant must format at full precision");
                let reparsed = Instant::parse_iso8601(&written, scale, default_opts)
                    .expect("written ISO 8601 text must parse back");
                assert_eq!(reparsed, inst);
            }
        }
    }

    if let Ok(cds) = decode_ccsds_cds(data, None, Some(CCSDS_AGENCY_1950_EPOCH_MJD)) {
        let wire = encode_ccsds_cds(cds, true).expect("decoded CDS must re-encode");
        let back = decode_ccsds_cds(&wire, None, Some(CCSDS_AGENCY_1950_EPOCH_MJD))
            .expect("re-encoded CDS must decode");
        assert_eq!(back, cds);
        let wire_no_p = encode_ccsds_cds(cds, false).expect("decoded CDS must encode T-field");
        let back_no_p = decode_ccsds_cds(
            &wire_no_p,
            Some(cds.p_field_byte()),
            Some(CCSDS_AGENCY_1950_EPOCH_MJD),
        )
        .expect("implicit P-field CDS must decode");
        assert_eq!(back_no_p, cds);
        let _ = Instant::from_ccsds_cds(cds);
    }

    if let Ok(cuc) = decode_ccsds_cuc(
        data,
        None,
        Some((TimeScale::Gpst, CCSDS_AGENCY_1950_EPOCH_MJD)),
    ) {
        let wire = encode_ccsds_cuc(cuc, true).expect("decoded CUC must re-encode");
        let back = decode_ccsds_cuc(
            &wire,
            None,
            Some((TimeScale::Gpst, CCSDS_AGENCY_1950_EPOCH_MJD)),
        )
        .expect("re-encoded CUC must decode");
        assert_eq!(back, cuc);
        let p = cuc.p_field().expect("decoded CUC must yield valid P-field");
        let wire_no_p = encode_ccsds_cuc(cuc, false).expect("decoded CUC must encode T-field");
        let back_no_p = decode_ccsds_cuc(
            &wire_no_p,
            Some(p),
            Some((TimeScale::Gpst, CCSDS_AGENCY_1950_EPOCH_MJD)),
        )
        .expect("implicit P-field CUC must decode");
        assert_eq!(back_no_p, cuc);
        let _ = Instant::from_ccsds_cuc(cuc);
    }

    // 2. Structured fuzzing across options, writers, GPS coords, and CCSDS codecs.
    let Ok(input) = FuzzInput::arbitrary(&mut Unstructured::new(data)) else {
        return;
    };

    let scale = pick_scale(input.scale_idx);
    let parse_opts = Iso8601Options::new()
        .with_allow_24_hour(input.allow_24_hour)
        .with_require_utc_designator(input.require_utc_designator)
        .with_allow_space_separator(input.allow_space_separator)
        .with_allow_ordinal_date(input.allow_ordinal_date)
        .with_allow_lowercase(input.allow_lowercase);

    let date_format = if input.ordinal_out {
        Iso8601DateFormat::Ordinal
    } else {
        Iso8601DateFormat::Calendar
    };
    let separator = if input.space_out {
        Iso8601Separator::Space
    } else {
        Iso8601Separator::T
    };
    let utc_suffix = if input.omit_utc_suffix {
        Iso8601UtcSuffix::None
    } else {
        Iso8601UtcSuffix::Auto
    };
    let fixed_fmt = Iso8601FormatOptions::fixed(input.fixed_digits % 22)
        .with_date_format(date_format)
        .with_separator(separator)
        .with_utc_suffix(utc_suffix);
    let full_fmt = Iso8601FormatOptions::full()
        .with_date_format(date_format)
        .with_separator(separator)
        .with_utc_suffix(utc_suffix);

    if let Ok(dt) = Iso8601DateTime::parse(&input.text, scale, parse_opts) {
        let inst = dt.to_instant();
        let written_full = inst
            .to_iso8601_with_options(full_fmt)
            .expect("parsed instant must format with full precision");
        let reparsed = Instant::parse_iso8601(&written_full, scale, Iso8601Options::default())
            .expect("written full-precision ISO 8601 text must parse back");
        assert_eq!(reparsed, inst);

        if let Ok(written_fixed) = inst.to_iso8601_with_options(fixed_fmt) {
            let _ = Instant::parse_iso8601(&written_fixed, scale, Iso8601Options::default())
                .expect("written fixed-precision ISO 8601 text must parse back");
        }
    }

    // Exercise writers from arbitrary JulianDateSplit and Nanos instants.
    let candidates = [
        JulianDateSplit::new(input.jd_whole, input.jd_fraction)
            .ok()
            .map(|jd| Instant::from_julian_date(scale, jd)),
        Some(Instant::from_nanos(scale, input.nanos)),
        Instant::from_gps_coord_seconds(scale, input.gps_seconds).ok(),
    ];

    let day_width = if input.day_width_24 {
        CdsDayWidth::Bits24
    } else {
        CdsDayWidth::Bits16
    };
    let resolution = match input.submillis_sel % 3 {
        0 => CdsSubmillisResolution::None,
        1 => CdsSubmillisResolution::Microseconds,
        _ => CdsSubmillisResolution::Picoseconds,
    };
    let cds_epoch = match input.agency_mjd {
        Some(mjd) => CdsEpoch::Agency { mjd },
        None => CdsEpoch::Standard1958,
    };
    let cuc_epoch = match input.agency_mjd {
        Some(epoch_mjd) => CucEpoch::Agency {
            scale: pick_scale(input.cuc_agency_scale_idx),
            epoch_mjd,
        },
        None => CucEpoch::Standard1958Tai,
    };

    for inst in candidates.into_iter().flatten() {
        for fmt in [fixed_fmt, full_fmt] {
            if let Ok(written) = inst.to_iso8601_with_options(fmt) {
                let reparsed = Instant::parse_iso8601(&written, inst.scale, Iso8601Options::default())
                    .expect("any written ISO 8601 timestamp must parse back");
                if matches!(fmt.precision, Iso8601Precision::Full) {
                    let rewritten = reparsed
                        .to_iso8601_with_options(fmt)
                        .expect("reparsed full-precision instant must format identically");
                    assert_eq!(rewritten, written);
                }
            }
        }

        if let Ok(sec) = inst.gps_coord_seconds() {
            assert!(sec.is_finite());
        }
        if let Ok(split_s) = inst.gps_coord_seconds_split() {
            assert!(split_s.frac_s.is_finite());
            let _ = GpsCoordSeconds::to_instant(split_s);
        }
        if let Ok(days) = inst.gps_coord_days() {
            assert!(days.fraction.is_finite());
            let _ = GpsCoordDays::to_instant(days);
        }
        if let Ok(mjd) = inst.mjd_split() {
            assert!(mjd.mjd_whole.is_finite() && mjd.fraction.is_finite());
            let _ = ModifiedJulianDateSplit::to_instant(mjd);
        }

        if let Ok(cds) = inst.to_ccsds_cds(cds_epoch, day_width, resolution) {
            let wire = encode_ccsds_cds(cds, true).expect("produced CDS must encode");
            let back = decode_ccsds_cds(&wire, None, input.agency_mjd)
                .expect("encoded CDS must decode");
            assert_eq!(back, cds);
            let _ = Instant::from_ccsds_cds(back)
                .expect("produced CDS must convert back to Instant");
        }

        if let Ok(cuc) = inst.to_ccsds_cuc(cuc_epoch, input.cuc_coarse, input.cuc_fine) {
            let wire = encode_ccsds_cuc(cuc, true).expect("produced CUC must encode");
            let agency = match cuc_epoch {
                CucEpoch::Agency { scale, epoch_mjd } => Some((scale, epoch_mjd)),
                _ => None,
            };
            let back = decode_ccsds_cuc(&wire, None, agency).expect("encoded CUC must decode");
            assert_eq!(back, cuc);
            let _ = Instant::from_ccsds_cuc(back)
                .expect("produced CUC must convert back to Instant");
        }
    }

    // Exercise raw CDS/CUC decoders with fuzzed implicit P-fields.
    if let Ok(cds) = decode_ccsds_cds(&input.raw_bytes, input.implicit_cds_p, input.agency_mjd) {
        let wire = encode_ccsds_cds(cds, true).expect("decoded CDS must encode");
        let back = decode_ccsds_cds(&wire, None, input.agency_mjd).expect("re-encoded CDS must decode");
        assert_eq!(back, cds);
    }
    if let Ok(p) = CcsdsCucPField::new(input.agency_mjd.is_some(), input.cuc_coarse, input.cuc_fine) {
        let agency = input
            .agency_mjd
            .map(|mjd| (pick_scale(input.cuc_agency_scale_idx), mjd));
        if let Ok(cuc) = decode_ccsds_cuc(&input.raw_bytes, Some(p), agency) {
            let wire = encode_ccsds_cuc(cuc, true).expect("decoded CUC must encode");
            let back = decode_ccsds_cuc(&wire, None, agency).expect("re-encoded CUC must decode");
            assert_eq!(back, cuc);
        }
    }
});
