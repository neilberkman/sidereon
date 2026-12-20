use std::process::Command;

use sidereon_core::data::{
    allowed_hosts, archive_url, canonical_filename, catalog, cddis_archive_url, default_sample,
    default_sample_for_date, distribution_location_for_identity, dted_block_dir,
    dted_cache_relpath, dted_tile_filename, gim_date_candidates, latest_ops_ultra_sp3, mgex_clk,
    mgex_ionex, mgex_nav, mgex_sp3, newest_published_product, no_open_mirrors, open_mirror_code,
    ops_ultra_sp3, parse_archive_listing, parse_skadi_tile_id, predicted_ionex,
    predicted_ionex_line_candidates, product, product_convention, product_solution_class,
    publication_listing_urls, published_issue_age_minutes, rapid_ionex, resolve_first_published,
    skadi_archive_url, skadi_band, skadi_source_entry, skadi_tile_id, sp3_content_start_convention,
    space_weather_archive_url, space_weather_cache_relpath, space_weather_filename,
    space_weather_source_entry, station_obs, station_obs_filename, station_obs_protocol,
    station_obs_url, supported_samples, terrain_tile_index, ultra_issue_candidates,
    ultra_sp3_locations, validate_exact_product_set, AnalysisCenter, ArchiveCompression,
    ArchiveProtocol, CelestrakGpFormat, CelestrakGpQuery, CelestrakGpSpecial, DataCatalogError,
    DistributionSource, ExactProductSetError, ProductCampaign, ProductDate, ProductDateTime,
    ProductFormat, ProductPublisher, ProductRequest, ProductType, PublishedProduct, SolutionClass,
    Sp3ContentStartConvention, SpaceWeatherProduct, UltraIssue,
};

fn assert_gp_byte_accounting(body: &[u8], response: &sidereon_core::data::CelestrakGpResponse) {
    use sidereon_core::astro::omm;
    let source = std::str::from_utf8(&body[ignored_gp_prefix(body)..]).unwrap();
    let trimmed = source.trim();
    let container = if trimmed.starts_with('<') {
        Some((
            omm::parse_xml_all(trimmed).unwrap(),
            source.len() - source.trim_start().len(),
        ))
    } else if trimmed.starts_with(['[', '{']) {
        Some((omm::parse_json_array(source).unwrap(), 0))
    } else if trimmed
        .lines()
        .next()
        .is_some_and(|header| header.contains(',') && !header.contains('='))
    {
        Some((
            omm::parse_csv_array(trimmed).unwrap(),
            source.len() - source.trim_start().len(),
        ))
    } else {
        None
    };
    let mut segments = response
        .records
        .iter()
        .map(|record| {
            (
                record.record_index,
                record.line_number,
                record.raw.as_bytes(),
                matches!(
                    record.payload,
                    sidereon_core::data::CelestrakGpPayload::Tle(_)
                ) || container.is_none(),
            )
        })
        .chain(response.rejected.iter().map(|record| {
            (
                record.record_index,
                record.line_number,
                record.raw.as_bytes(),
                rejection_uses_start(&record.reason, container.is_none()),
            )
        }))
        .collect::<Vec<_>>();
    segments.sort_by_key(|segment| segment.0);
    for (position, segment) in segments.iter().enumerate() {
        assert_eq!(segment.0, position + 1);
        if let Some((array, offset)) = &container {
            let expected =
                source_line(source.as_bytes(), offset + array.spans[position].byte_start);
            assert_eq!(segment.1, Some(expected));
        }
        if let Some(reported) = segment.1 {
            let offset = segments[..position]
                .iter()
                .map(|part| part.2.len())
                .sum::<usize>();
            let first = source_line(&body[ignored_gp_prefix(body)..], offset);
            let last = source_line(
                &body[ignored_gp_prefix(body)..],
                offset + segment.2.len().saturating_sub(1),
            );
            assert!(
                (first..=last).contains(&reported),
                "line {reported} outside {first}..={last}"
            );
            if segment.3 {
                let raw = std::str::from_utf8(segment.2).unwrap();
                let significant = raw
                    .find(|character: char| !character.is_whitespace())
                    .unwrap();
                assert_eq!(
                    reported,
                    source_line(&body[ignored_gp_prefix(body)..], offset + significant)
                );
            }
        }
    }
    let accounted = &body[ignored_gp_prefix(body)..];
    assert_eq!(
        segments
            .iter()
            .flat_map(|segment| segment.2.iter().copied())
            .collect::<Vec<_>>(),
        accounted
    );
}

fn rejection_uses_start(
    reason: &sidereon_core::data::CelestrakGpRejectionReason,
    non_container: bool,
) -> bool {
    use sidereon_core::astro::omm::OmmError;
    use sidereon_core::data::{CelestrakGpRejectionReason as R, CelestrakGpStructuralError as S};
    matches!(
        reason,
        R::Structural(S::IncompleteRecord | S::InvalidTleStructure | S::UnexpectedContent)
    ) || (non_container
        && match reason {
            R::Tle(_) => false,
            R::Structural(_) => true,
            R::Omm(error) => !matches!(
                error,
                OmmError::MalformedLine { .. }
                    | OmmError::InvalidField { .. }
                    | OmmError::DuplicateField { .. }
                    | OmmError::UnitMismatch { .. }
                    | OmmError::Epoch(_)
            ),
        })
}

#[test]
fn celestrak_start_line_invariant_rejects_a_line_inside_the_record() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let body = include_bytes!("fixtures/omm/25544.tle");
    let mut response = parse_celestrak_gp_response(body, CelestrakGpFormat::Tle).unwrap();
    response.records[0].line_number = Some(source_line(
        body,
        body.iter().position(|byte| *byte == b'\n').unwrap() + 1,
    ));
    assert!(std::panic::catch_unwind(|| assert_gp_byte_accounting(body, &response)).is_err());

    for (body, format) in [
        (
            include_bytes!("fixtures/omm/24876.xml").as_slice(),
            CelestrakGpFormat::Xml,
        ),
        (
            include_bytes!("fixtures/omm/24876.json").as_slice(),
            CelestrakGpFormat::Json,
        ),
    ] {
        let mut response = parse_celestrak_gp_response(body, format).unwrap();
        response.records[0].line_number = response.records[0].line_number.map(|line| line + 1);
        assert!(std::panic::catch_unwind(|| assert_gp_byte_accounting(body, &response)).is_err());
    }
    let body = b"\n\nOBJECT_NAME = X\n";
    let mut response = parse_celestrak_gp_response(body, CelestrakGpFormat::Kvn).unwrap();
    assert_gp_byte_accounting(body, &response);
    response.rejected[0].line_number = Some(source_line(body, 0));
    assert!(std::panic::catch_unwind(|| assert_gp_byte_accounting(body, &response)).is_err());
}

fn ignored_gp_prefix(body: &[u8]) -> usize {
    usize::from(body.starts_with(&[0xef, 0xbb, 0xbf])) * 3
}

fn source_line(body: &[u8], offset: usize) -> usize {
    let mut line = 1;
    let mut index = 0;
    while index < offset.min(body.len()) {
        if matches!(body[index], b'\r' | b'\n') {
            let first = body[index];
            index += 1;
            if index < body.len() && matches!((first, body[index]), (b'\r', b'\n') | (b'\n', b'\r'))
            {
                index += 1;
            }
            line += 1;
        } else {
            index += 1;
        }
    }
    line
}

#[test]
fn celestrak_tle_errors_follow_physical_element_lines() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let lines = include_str!("fixtures/omm/25544.tle")
        .lines()
        .collect::<Vec<_>>();
    let mut bad = lines[2].as_bytes().to_vec();
    bad[68] = if bad[68] == b'9' { b'0' } else { bad[68] + 1 };
    let bad = String::from_utf8(bad).unwrap();
    for (format, body) in [
        (CelestrakGpFormat::TwoLine, format!("{}\n\n{bad}", lines[1])),
        (
            CelestrakGpFormat::Tle,
            format!("{}\r\r\n{}\r\r\n{bad}", lines[0], lines[1]),
        ),
    ] {
        let expected = source_line(body.as_bytes(), body.find(&bad).unwrap());
        let response = parse_celestrak_gp_response(body.as_bytes(), format).unwrap();
        assert!(response.records.is_empty());
        assert_eq!(response.rejected.len(), 1);
        assert_eq!(response.rejected[0].line_number, Some(expected));
        assert_eq!(response.rejected[0].raw, body);
    }
}

#[test]
fn celestrak_blank_pairs_and_checksum_recovery_have_exact_outcomes() {
    use sidereon_core::data::{
        parse_celestrak_gp_response, CelestrakGpRejectionReason as R,
        CelestrakGpStructuralError as S,
    };
    let lines = include_str!("fixtures/omm/25544.tle")
        .lines()
        .collect::<Vec<_>>();
    let expected_name =
        sidereon_core::astro::omm::parse_json_array(include_str!("fixtures/omm/25544.json"))
            .unwrap()
            .omms
            .remove(0)
            .object_name;
    for format in [CelestrakGpFormat::TwoLine, CelestrakGpFormat::ThreeLine] {
        let name = if format == CelestrakGpFormat::ThreeLine {
            format!("0 {}\n\n", lines[0])
        } else {
            String::new()
        };
        let body = format!("{name}{}\n \n\t\n{}", lines[1], lines[2]);
        let response = parse_celestrak_gp_response(body.as_bytes(), format).unwrap();
        assert_eq!(response.records.len(), 1);
        assert!(response.rejected.is_empty());
        let record = &response.records[0];
        assert_eq!(record.record_index, 1);
        assert_eq!(record.line_number, Some(source_line(body.as_bytes(), 0)));
        assert_eq!(record.raw, body);
        assert_eq!(
            record.object_name,
            if format == CelestrakGpFormat::ThreeLine {
                expected_name.clone()
            } else {
                None
            }
        );
        assert_gp_byte_accounting(body.as_bytes(), &response);
    }
    let mut bad = lines[2].as_bytes().to_vec();
    bad[68] = b'X';
    let bad = String::from_utf8(bad).unwrap();
    for format in [
        CelestrakGpFormat::TwoLine,
        CelestrakGpFormat::Tle,
        CelestrakGpFormat::ThreeLine,
    ] {
        let name = match format {
            CelestrakGpFormat::TwoLine => String::new(),
            CelestrakGpFormat::ThreeLine => format!("0 {}\n", lines[0]),
            _ => format!("{}\n", lines[0]),
        };
        let rejected = format!("STRAY\n{name}{}\n{bad}\n\n", lines[1]);
        let good = format!("{name}{}\n{}", lines[1], lines[2]);
        let body = format!("{rejected}{good}");
        let response = parse_celestrak_gp_response(body.as_bytes(), format).unwrap();
        assert_eq!(response.records.len(), 1);
        assert_eq!(response.rejected.len(), 1);
        assert_eq!(response.rejected[0].record_index, 1);
        assert_eq!(
            response.rejected[0].line_number,
            Some(source_line(body.as_bytes(), 0))
        );
        assert_eq!(response.rejected[0].raw, rejected);
        assert_eq!(
            response.rejected[0].reason,
            R::Structural(S::InvalidTleStructure)
        );
        assert_eq!(response.records[0].record_index, 2);
        assert_eq!(
            response.records[0].line_number,
            Some(source_line(body.as_bytes(), rejected.len()))
        );
        assert_eq!(response.records[0].raw, good);
        assert_eq!(
            response.records[0].object_name,
            if format == CelestrakGpFormat::TwoLine {
                None
            } else {
                expected_name.clone()
            }
        );
        assert_gp_byte_accounting(body.as_bytes(), &response);
    }
}

#[test]
fn celestrak_kvn_whitespace_classification_matches_the_reader() {
    use sidereon_core::astro::omm::parse_kvn;
    use sidereon_core::data::parse_celestrak_gp_response;
    let body = format!(
        "\x0bCOMMENT header\n\u{a0}{}",
        include_str!("fixtures/omm/24876.kvn")
    );
    let expected = parse_kvn(&body).unwrap();
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert!(response.rejected.is_empty());
    assert_eq!(response.records.len(), 1);
    assert_eq!(response.records[0].to_omm().unwrap(), expected);
    assert_eq!(
        response.records[0].line_number,
        Some(source_line(body.as_bytes(), body.find("COMMENT").unwrap()))
    );
    assert_gp_byte_accounting(body.as_bytes(), &response);
}

#[test]
fn celestrak_corrupted_element_prefixes_never_become_names() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let a = include_str!("fixtures/omm/25544.tle")
        .lines()
        .collect::<Vec<_>>();
    let b = include_str!("fixtures/omm/24876.tle")
        .lines()
        .collect::<Vec<_>>();
    for checksum in [
        b'X',
        if a[1].as_bytes()[68] == b'9' {
            b'0'
        } else {
            a[1].as_bytes()[68] + 1
        },
    ] {
        let mut corrupt = a[1].as_bytes().to_vec();
        corrupt[68] = checksum;
        let corrupt = String::from_utf8(corrupt).unwrap();
        let body = format!("NAME_A\n{corrupt}\n{}\n{}", b[1], b[2]);
        let response =
            parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
        assert_eq!(response.records.len(), 1);
        assert_eq!(response.records[0].object_name, None);
        assert_eq!(response.records[0].record_index, 2);
        assert_eq!(
            response.records[0].line_number,
            Some(source_line(body.as_bytes(), body.find(b[1]).unwrap()))
        );
        assert_eq!(response.records[0].raw, format!("{}\n{}", b[1], b[2]));
        assert_eq!(response.rejected.len(), 1);
        assert_eq!(response.rejected[0].raw, format!("NAME_A\n{corrupt}\n"));
        for record in &response.records {
            assert!(!record
                .object_name
                .as_deref()
                .unwrap_or("")
                .starts_with("1 "));
            assert!(!record
                .object_name
                .as_deref()
                .unwrap_or("")
                .starts_with("2 "));
        }
        assert_eq!(
            response.rejected[0].line_number,
            Some(source_line(body.as_bytes(), 0))
        );
    }
}

#[test]
fn celestrak_tle_responses_match_the_file_reader() {
    use sidereon_core::astro::sgp4::{parse_tle_file, MinutesSinceEpoch, Satellite};
    use sidereon_core::data::parse_celestrak_gp_response;
    let fixtures = [
        include_str!("fixtures/omm/25544.tle"),
        include_str!("fixtures/omm/24876.tle"),
        include_str!("fixtures/omm/28884.tle"),
        include_str!("fixtures/celestrak/stations.tle"),
    ];
    let mut accepted_files = 0;
    for fixture in fixtures {
        for ending in ["\n", "\r", "\r\n", "\n\r", "\r\r\n"] {
            for blanks in ["", "\n", " \n\t\n"] {
                for format in [
                    CelestrakGpFormat::Tle,
                    CelestrakGpFormat::ThreeLine,
                    CelestrakGpFormat::TwoLine,
                ] {
                    let lines = fixture.lines().collect::<Vec<_>>();
                    let mut source = Vec::new();
                    for record in lines.as_chunks::<3>().0 {
                        if format != CelestrakGpFormat::TwoLine {
                            source.push(if format == CelestrakGpFormat::ThreeLine {
                                format!("0 {}", record[0])
                            } else {
                                record[0].to_string()
                            });
                        }
                        source.push(format!(" {} ", record[1]));
                        source.push(format!(" {} ", record[2]));
                    }
                    let body = source.join(&format!("\n{blanks}")).replace('\n', ending);
                    let file = parse_tle_file(&body);
                    let response = parse_celestrak_gp_response(body.as_bytes(), format).unwrap();
                    // Their line-number definitions intentionally differ for
                    // bare CRs; only satellites and names are compared here.
                    if file.rejected.is_empty() {
                        accepted_files += 1;
                        assert_eq!(response.records.len(), file.satellites.len());
                        assert!(response.rejected.is_empty());
                        for (record, expected) in response.records.iter().zip(&file.satellites) {
                            assert_eq!(record.object_name.as_deref().unwrap_or(""), expected.name);
                            let satellite =
                                Satellite::from_elements(&record.to_element_set().unwrap())
                                    .unwrap();
                            for minutes in [0.0, 90.0] {
                                assert_eq!(
                                    satellite.propagate(MinutesSinceEpoch(minutes)).unwrap(),
                                    expected
                                        .satellite
                                        .propagate(MinutesSinceEpoch(minutes))
                                        .unwrap()
                                );
                            }
                        }
                    }
                    assert_gp_byte_accounting(body.as_bytes(), &response);
                }
            }
        }
    }
    assert!(accepted_files > 0);
}

#[test]
fn celestrak_kvn_starts_skip_ignored_blank_lines() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let valid = include_str!("fixtures/omm/24876.kvn");
    for suffix in [
        valid.to_string(),
        valid.replace("EPOCH          = 2026-06-16T04:54:23.504544", ""),
    ] {
        for prefix in [String::new(), format!("{valid}\n\n")] {
            let expected_index = if prefix.is_empty() { 1 } else { 2 };
            let body = format!("{prefix}\n\n{suffix}");
            let expected = source_line(body.as_bytes(), body.rfind("CCSDS_OMM_VERS").unwrap());
            let response =
                parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
            let actual = response
                .records
                .iter()
                .map(|record| (record.record_index, record.line_number))
                .chain(
                    response
                        .rejected
                        .iter()
                        .map(|record| (record.record_index, record.line_number)),
                )
                .find(|(index, _)| *index == expected_index)
                .map(|(_, line)| line)
                .unwrap();
            assert_eq!(actual, Some(expected));
            assert_gp_byte_accounting(body.as_bytes(), &response);
        }
    }
}

#[test]
fn celestrak_non_gp_structures_share_an_excerpt_error() {
    use sidereon_core::data::parse_celestrak_gp_response;
    for (format, body) in [
        (CelestrakGpFormat::Tle, "1 error"),
        (CelestrakGpFormat::ThreeLine, "Service Unavailable"),
        (CelestrakGpFormat::TwoLine, "1 error"),
        (CelestrakGpFormat::Kvn, "error = x"),
        (
            CelestrakGpFormat::Json,
            "{\"error\":\"Service Unavailable\"}",
        ),
        (CelestrakGpFormat::JsonPretty, "[1,2]"),
        (CelestrakGpFormat::Csv, "Service Unavailable"),
        (CelestrakGpFormat::Xml, "<error>Service Unavailable</error>"),
    ] {
        assert!(
            matches!(parse_celestrak_gp_response(body.as_bytes(), format),
            Err(DataCatalogError::InvalidCelestrakGpResponse { reason, .. }) if reason.contains(&format!("{body:?}"))),
            "{format:?}: {body}"
        );
    }
}

#[test]
fn celestrak_json_eof_and_control_positions_are_always_located() {
    use sidereon_core::data::parse_celestrak_gp_response;
    for body in [
        "[{\"OBJECT_NAME\":\"X\"}\n",
        "[{\"OBJECT_NAME\":\"é",
        "[{\"OBJECT_NAME\":\"é\n",
        "[{\"OBJECT_NAME\":\"a\nb\"}]",
        "[{\"OBJECT_NAME\":\"a\tb\"}]",
    ] {
        match parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Json) {
            Err(DataCatalogError::InvalidCelestrakGpResponse { line, column, .. }) => {
                assert!(line.is_some(), "{body:?}");
                assert!(column.is_some(), "{body:?}");
                let offset = if body.contains("\"}") && body.ends_with('\n') {
                    body.len()
                } else if let Some(control) = body.find(['\n', '\t']) {
                    control
                } else {
                    body.char_indices().last().unwrap().0
                };
                let expected_line = source_line(body.as_bytes(), offset);
                let start = body[..offset].rfind('\n').map_or(0, |at| at + 1);
                let expected_column = body[start..offset].chars().count() + 1;
                assert_eq!(
                    (line, column),
                    (Some(expected_line), Some(expected_column)),
                    "{body:?}"
                );
            }
            other => panic!("unexpected result: {other:?}"),
        }
    }
}

#[test]
fn celestrak_gp_urls_cover_every_selector_and_format() {
    use CelestrakGpFormat as F;
    use CelestrakGpQuery as Q;
    let root = "https://celestrak.org/NORAD/elements/gp.php";
    let selectors = [
        (Q::Group("gps-ops"), "GROUP=gps-ops"),
        (Q::CatalogNumber(123_456), "CATNR=123456"),
        (Q::InternationalDesignator("2020-025"), "INTDES=2020-025"),
        (Q::Name("COSMOS 2251 DEB"), "NAME=COSMOS%202251%20DEB"),
        (Q::Special(CelestrakGpSpecial::Gpz), "SPECIAL=GPZ"),
        (Q::Special(CelestrakGpSpecial::GpzPlus), "SPECIAL=GPZ-PLUS"),
        (Q::Special(CelestrakGpSpecial::Decaying), "SPECIAL=DECAYING"),
    ];
    for (query, expected) in selectors {
        assert_eq!(
            sidereon_core::data::celestrak_gp_url(query, F::Csv),
            Ok(format!("{root}?{expected}&FORMAT=CSV"))
        );
    }

    let formats = [
        (F::Tle, "TLE"),
        (F::ThreeLine, "3LE"),
        (F::TwoLine, "2LE"),
        (F::Xml, "XML"),
        (F::Kvn, "KVN"),
        (F::Json, "JSON"),
        (F::JsonPretty, "JSON-PRETTY"),
        (F::Csv, "CSV"),
    ];
    for (format, expected) in formats {
        assert_eq!(
            sidereon_core::data::celestrak_gp_url(Q::CatalogNumber(25544), format),
            Ok(format!("{root}?CATNR=25544&FORMAT={expected}"))
        );
    }
}

#[test]
fn celestrak_gp_urls_reject_invalid_selectors() {
    use CelestrakGpQuery as Q;
    for query in [Q::Group(""), Q::Group("gps&ops"), Q::CatalogNumber(0)] {
        assert!(matches!(
            sidereon_core::data::celestrak_gp_url(query, CelestrakGpFormat::Json),
            Err(DataCatalogError::InvalidCelestrakGpSelector { .. })
        ));
    }
    for value in ["20-025", "2020-25", "2020/025", "202A-025"] {
        assert!(sidereon_core::data::celestrak_gp_url(
            Q::InternationalDesignator(value),
            CelestrakGpFormat::Json
        )
        .is_err());
    }
    for name in ["", " ", "\t"] {
        assert!(
            sidereon_core::data::celestrak_gp_url(Q::Name(name), CelestrakGpFormat::Json).is_err()
        );
    }
}

#[test]
fn constellation_sources_are_cataloged_and_allowlisted() {
    use sidereon_core::data::{
        celestrak_constellation_url, celestrak_gp_source_entry, navcen_constellation_url,
        navcen_source_entry,
    };
    use sidereon_core::GnssSystem;

    assert_eq!(celestrak_gp_source_entry().host, "celestrak.org");
    assert_eq!(navcen_source_entry().host, "www.navcen.uscg.gov");
    assert_eq!(
        navcen_constellation_url(),
        "https://www.navcen.uscg.gov/gps-constellation"
    );
    assert!(allowed_hosts().contains(&"www.navcen.uscg.gov"));
    assert_eq!(
        celestrak_constellation_url(GnssSystem::Gps, CelestrakGpFormat::Json),
        Ok("https://celestrak.org/NORAD/elements/gp.php?GROUP=gps-ops&FORMAT=JSON".to_string())
    );
    assert_eq!(
        celestrak_constellation_url(GnssSystem::Qzss, CelestrakGpFormat::Json),
        Ok("https://celestrak.org/NORAD/elements/gp.php?GROUP=gnss&FORMAT=JSON".to_string())
    );
    let listing = include_str!("fixtures/celestrak/current_data_groups.tsv");
    for (system, label) in [
        (GnssSystem::Gps, "GPS Operational"),
        (GnssSystem::Glonass, "GLONASS Operational"),
        (GnssSystem::Galileo, "Galileo"),
        (GnssSystem::BeiDou, "Beidou"),
        (GnssSystem::Qzss, "GNSS"),
        (GnssSystem::Navic, "GNSS"),
        (GnssSystem::Sbas, "Satellite-Based Augmentation System"),
    ] {
        let tail = listing.split_once(label).expect("archived listing label").1;
        let group = tail
            .split_once("gp.php?GROUP=")
            .expect("archived group link")
            .1
            .split_once('&')
            .expect("archived group query")
            .0;
        assert_eq!(sidereon_core::constellation::celestrak_group(system), group);
    }
}

#[test]
fn celestrak_gp_response_classification_is_typed() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let format = CelestrakGpFormat::Json;
    assert_eq!(
        parse_celestrak_gp_response(b" \r\n", format),
        Err(DataCatalogError::EmptyCelestrakGpResponse)
    );
    assert_eq!(
        parse_celestrak_gp_response(b"No GP data found", format),
        Err(DataCatalogError::CelestrakGpDataNotFound)
    );
    assert_eq!(
        parse_celestrak_gp_response("\u{feff}No GP data found".as_bytes(), format),
        Err(DataCatalogError::CelestrakGpDataNotFound)
    );
    assert_eq!(
        parse_celestrak_gp_response(b"<!DOCTYPE html><title>503</title>", format),
        Err(DataCatalogError::CelestrakGpHtmlResponse)
    );
    assert!(matches!(
        parse_celestrak_gp_response(b"not json", format),
        Err(DataCatalogError::InvalidCelestrakGpResponse { reason, .. })
            if reason.contains("line 1 column 2")
    ));

    let tle = include_bytes!("fixtures/omm/25544.tle");
    assert_eq!(
        parse_celestrak_gp_response(tle, CelestrakGpFormat::Tle)
            .expect("valid TLE response")
            .records
            .len(),
        1
    );
}

#[test]
fn celestrak_generated_responses_preserve_every_non_bom_byte() {
    use sidereon_core::astro::omm::{
        encode_csv, encode_json, encode_kvn_lenient, encode_xml_lenient, parse_json_array,
    };
    use sidereon_core::data::parse_celestrak_gp_response;

    let omm = parse_json_array(include_str!("fixtures/omm/24876.json"))
        .unwrap()
        .omms
        .remove(0)
        .with_ccsds_header("2.0", "2026-06-17T05:00:00", "CELESTRAK")
        .unwrap();
    let mut invalid = omm.clone();
    invalid.mean_motion = Some(0.0);
    let tle = include_str!("fixtures/omm/24876.tle").trim_end();
    let tle_lines = tle.lines().collect::<Vec<_>>();
    let two_line = format!("{}\n{}", tle_lines[1], tle_lines[2]);
    let three_line = format!("0 {}\n{}\n{}", tle_lines[0], tle_lines[1], tle_lines[2]);
    let xml = |record: &sidereon_core::astro::omm::Omm| {
        let encoded = encode_xml_lenient(record).unwrap();
        encoded[encoded.find("<omm ").unwrap()..encoded.find("</omm>").unwrap() + 6].to_string()
    };
    let json = format!(
        "[{},\n\n{},\n{}]",
        encode_json(&omm).unwrap(),
        encode_json(&invalid).unwrap(),
        encode_json(&omm).unwrap()
    );
    let bases = [
        (
            CelestrakGpFormat::Tle,
            format!("{tle}\n\nSTRAY é\n{tle}\n{tle}").into_bytes(),
        ),
        (
            CelestrakGpFormat::ThreeLine,
            format!("{three_line}\n\nSTRAY é\n{three_line}\n{three_line}").into_bytes(),
        ),
        (
            CelestrakGpFormat::TwoLine,
            format!("{two_line}\n\nSTRAY é\n{two_line}\n{two_line}").into_bytes(),
        ),
        (
            CelestrakGpFormat::Xml,
            format!(
                "<ndm>{}\n\n{}\n{}</ndm>",
                xml(&omm),
                xml(&invalid),
                xml(&omm)
            )
            .into_bytes(),
        ),
        (
            CelestrakGpFormat::Kvn,
            format!(
                "{}\n\n{}\n{}",
                encode_kvn_lenient(&omm).unwrap(),
                encode_kvn_lenient(&invalid).unwrap(),
                encode_kvn_lenient(&omm).unwrap()
            )
            .into_bytes(),
        ),
        (CelestrakGpFormat::Json, json.clone().into_bytes()),
        (CelestrakGpFormat::JsonPretty, json.into_bytes()),
        (
            CelestrakGpFormat::Csv,
            encode_csv(&[omm.clone(), invalid, omm])
                .unwrap()
                .into_bytes(),
        ),
    ];
    let endings: [&[u8]; 5] = [b"\n", b"\r", b"\r\n", b"\n\r", b"\r\r\n"];
    let mut state = 0x6a09_e667_f3bc_c909_u64;
    let mut counts = [(0usize, 0usize); 8];
    for _ in 0..20_000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let format_index = (state as usize) % bases.len();
        let (format, base) = &bases[format_index];
        let ending = endings[((state >> 8) as usize) % endings.len()];
        let mut body = base
            .split(|byte| *byte == b'\n')
            .collect::<Vec<_>>()
            .join(ending);
        match (state >> 16) % 8 {
            0 => {
                body.splice(0..0, [0xef, 0xbb, 0xbf]);
            }
            1 => {
                body.splice(0..0, ending.iter().copied());
            }
            2 => body.extend_from_slice(ending),
            3 if !body.is_empty() => {
                let at = ((state >> 24) as usize) % body.len();
                body[at] = b'X';
            }
            4 => body.extend_from_slice("é".as_bytes()),
            5 => body.extend_from_slice(b"\0"),
            _ => {}
        };
        if let Ok(response) = parse_celestrak_gp_response(&body, *format) {
            assert_gp_byte_accounting(&body, &response);
            counts[format_index].0 += response.records.len();
            counts[format_index].1 += response.rejected.len();
            if matches!(
                format,
                CelestrakGpFormat::Tle | CelestrakGpFormat::ThreeLine | CelestrakGpFormat::TwoLine
            ) {
                for record in &response.records {
                    let name = record.object_name.as_deref().unwrap_or("");
                    assert!(!name.starts_with("1 ") && !name.starts_with("2 "));
                }
                let text = std::str::from_utf8(&body)
                    .unwrap()
                    .trim_start_matches('\u{feff}');
                let file = sidereon_core::astro::sgp4::parse_tle_file(text);
                // Compare where both readers see the same logical lines. A bare
                // CR inside a std::lines name belongs to that name only in the
                // file reader; physical line numbers also need not agree.
                let same_lines = text.lines().all(|line| !line.trim().contains('\r'));
                if *format == CelestrakGpFormat::Tle && file.rejected.is_empty() && same_lines {
                    assert_eq!(response.records.len(), file.satellites.len());
                    for (record, satellite) in response.records.iter().zip(file.satellites) {
                        assert_eq!(record.object_name.as_deref().unwrap_or(""), satellite.name);
                    }
                }
            }
        }
    }
    for (index, (accepted, rejected)) in counts.into_iter().enumerate() {
        assert!(
            accepted > 0 && rejected > 0,
            "{:?}: {accepted} accepted, {rejected} rejected",
            bases[index].0
        );
    }
}

#[test]
fn celestrak_repeat_download_body_preserves_backoff_details() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let archived = include_str!("fixtures/celestrak/repeat_download.txt").replace('\n', "\r\n");
    assert_eq!(
        parse_celestrak_gp_response(archived.as_bytes(), CelestrakGpFormat::Tle),
        Err(DataCatalogError::CelestrakGpNotModified {
            query: Some("GROUP=active".to_string()),
            last_successful_download: Some("2026-03-26 08:10:22 UTC".to_string()),
        })
    );
    let body = b"GP data has not updated since your last successful\r\ndownload of NAME=Look at This at 2026-03-26 08:10:22 UTC.\r\nData is updated once every 2 hours.\r\n";
    assert_eq!(
        parse_celestrak_gp_response(body, CelestrakGpFormat::Tle),
        Err(DataCatalogError::CelestrakGpNotModified {
            query: Some("NAME=Look at This".to_string()),
            last_successful_download: Some("2026-03-26 08:10:22 UTC".to_string()),
        })
    );
    let wrapped = b"GP data has not updated since your last successful download\r\nof NAME=  Look  at  This   at 2026-03-26 08:10:22 UTC.\r\nData is updated once every 2 hours.\r\n";
    assert_eq!(
        parse_celestrak_gp_response(wrapped, CelestrakGpFormat::Json),
        Err(DataCatalogError::CelestrakGpNotModified {
            query: Some("NAME=  Look  at  This".to_string()),
            last_successful_download: Some("2026-03-26 08:10:22 UTC".to_string()),
        })
    );
}

#[test]
fn celestrak_tle_whitespace_and_partial_failures_keep_source_locations() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let tle = include_str!("fixtures/omm/25544.tle");
    let lines: Vec<_> = tle.lines().collect();
    let body = format!(
        "\n\n{}\n{}\n{}\n\n{}\n{}\n{}\n",
        lines[0], lines[1], lines[2], lines[0], lines[1], lines[2]
    );
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    assert_eq!(response.records.len(), 2);
    assert!(response.rejected.is_empty());
    assert_eq!(response.records[0].record_index, 1);
    assert_eq!(response.records[0].line_number, Some(3));
    assert!(response.records[0].raw.starts_with("\n\n"));
    assert_eq!(response.records[1].record_index, 2);
    assert!(response.records[1].raw.starts_with('\n'));
    assert_gp_byte_accounting(body.as_bytes(), &response);

    let padded = format!("\n\n{tle}\n\n");
    let response = parse_celestrak_gp_response(padded.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    assert_eq!(response.records.len(), 1);
    assert!(response.rejected.is_empty());
}

#[test]
fn celestrak_kvn_rejects_leading_content_without_discarding_the_message() {
    use sidereon_core::astro::omm::{encode_kvn, parse_json_array};
    use sidereon_core::data::parse_celestrak_gp_response;
    let mut source = parse_json_array(include_str!("fixtures/omm/24876.json"))
        .unwrap()
        .omms
        .remove(0);
    let conventions =
        sidereon_core::astro::omm::parse_xml(include_str!("fixtures/omm/24876.xml")).unwrap();
    source.center_name = conventions.center_name;
    source.ref_frame = conventions.ref_frame;
    source.time_system = conventions.time_system;
    source.mean_element_theory = conventions.mean_element_theory;
    let source = source
        .with_ccsds_header("2.0", "2026-06-16T05:00:00", "CELESTRAK")
        .unwrap();
    let body = format!("BAD PREFIX\n{}", encode_kvn(&source).unwrap());
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(response.records.len(), 1);
    assert_eq!(response.rejected[0].line_number, Some(1));
    assert_eq!(response.rejected[0].raw, "BAD PREFIX\n");

    // The KVN reader assigns a leading COMMENT to the message that follows it.
    let body = format!("COMMENT before version\n{}", encode_kvn(&source).unwrap());
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(response.records.len(), 1);
    assert!(response.rejected.is_empty());
    assert_eq!(response.records[0].raw, body);

    let indented = encode_kvn(&source)
        .unwrap()
        .replacen("CCSDS_OMM_VERS", "  CCSDS_OMM_VERS", 1);
    let response =
        parse_celestrak_gp_response(indented.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(response.records.len(), 1);
    assert!(response.rejected.is_empty());

    let message = encode_kvn(&source).unwrap();
    let body = format!("{message}COMMENT for next message\n{message}");
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(response.records.len(), 2);
    assert!(response.rejected.is_empty());
    assert!(response.records[1]
        .raw
        .starts_with("COMMENT for next message\n"));

    let body = format!("{message}COMMENT for next message\n\n{message}");
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(response.records.len(), 2);
    assert!(response.rejected.is_empty());
    assert!(response.records[1]
        .raw
        .starts_with("COMMENT for next message\n\n"));

    let body = format!("{message}COMMENTARY = not-a-comment\n{message}");
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(response.records.len(), 1);
    assert_eq!(response.rejected.len(), 1);
    assert!(matches!(
        response.rejected[0].reason,
        sidereon_core::data::CelestrakGpRejectionReason::Omm(_)
    ));
}

#[test]
fn celestrak_three_line_names_that_resemble_element_lines_are_names() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let tle = include_str!("fixtures/omm/25544.tle");
    let mut lines = tle.lines();
    let _original_name = lines.next().expect("name");
    let line1 = lines.next().expect("line 1");
    let line2 = lines.next().expect("line 2");

    for name in ["1 TEST SAT", "2 FAST"] {
        let body = format!("0 {name}\n{line1}\n{line2}");
        let records = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::ThreeLine)
            .expect("structured 3LE response");
        assert_eq!(records.records[0].object_name.as_deref(), Some(name));
    }
}

#[test]
fn celestrak_three_line_recovery_never_promotes_an_element_line_to_a_name() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let first: Vec<_> = include_str!("fixtures/omm/25544.tle").lines().collect();
    let second: Vec<_> = include_str!("fixtures/omm/24876.tle").lines().collect();
    let body = format!(
        "NAME\n{}\n{}\n{}\n{}\nGOOD\n{}\n{}",
        first[1], second[2], second[1], second[2], first[1], first[2]
    );
    let parsed = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    assert_eq!(parsed.records.len(), 2);
    assert_eq!(parsed.records[0].object_name, None);
    assert_eq!(parsed.records[1].object_name.as_deref(), Some("GOOD"));
    assert_eq!(parsed.rejected.len(), 1);
    assert_eq!(parsed.rejected[0].line_number, Some(1));
    assert_eq!(
        parsed.rejected[0].raw,
        format!("NAME\n{}\n{}\n", first[1], second[2])
    );

    let unprefixed = format!("NAME\n{}\n{}", first[1], first[2]);
    let parsed =
        parse_celestrak_gp_response(unprefixed.as_bytes(), CelestrakGpFormat::ThreeLine).unwrap();
    assert!(parsed.records.is_empty());
    assert_eq!(parsed.rejected.len(), 1);
    assert_eq!(parsed.rejected[0].raw, unprefixed);
}

#[test]
fn celestrak_tle_framing_rules_have_complete_outcomes() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let first: Vec<_> = include_str!("fixtures/omm/25544.tle").lines().collect();
    let second: Vec<_> = include_str!("fixtures/omm/24876.tle").lines().collect();
    let record = format!("{}\n{}\n{}", first[0], first[1], first[2]);

    let body = format!(
        "{}\n\n{}\n{}\n{record}\n{record}",
        first[0], first[1], first[2]
    );
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    assert_eq!(
        response
            .records
            .iter()
            .map(|record| (
                record.record_index,
                record.line_number,
                record.object_name.as_deref()
            ))
            .collect::<Vec<_>>(),
        vec![
            (1, Some(1), Some(first[0].trim())),
            (2, Some(5), Some(first[0].trim())),
            (3, Some(8), Some(first[0].trim()))
        ]
    );
    assert!(response.rejected.is_empty());
    assert!(response.records[0].raw.contains("\n\n"));
    assert_gp_byte_accounting(body.as_bytes(), &response);

    for orphan in [
        second[2].to_string(),
        format!("{} trailing", second[2]),
        second[2][..68].to_string(),
    ] {
        let body = format!("{record}\n{orphan}\n{}\n{}", second[1], second[2]);
        let response =
            parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
        assert_eq!(response.records.len(), 2);
        assert_eq!(response.records[0].record_index, 1);
        assert_eq!(
            response.records[0].object_name.as_deref(),
            Some(first[0].trim())
        );
        assert_eq!(response.rejected.len(), 1);
        assert_eq!(response.rejected[0].record_index, 2);
        assert_eq!(response.rejected[0].line_number, Some(4));
        assert_eq!(response.rejected[0].raw, format!("{orphan}\n"));
        assert_eq!(response.records[1].record_index, 3);
        assert_eq!(response.records[1].object_name, None);
        assert_eq!(
            response.records[1].raw,
            format!("{}\n{}", second[1], second[2])
        );
        assert_gp_byte_accounting(body.as_bytes(), &response);
    }

    let prefixed = format!("0 {}\n{}\n{}", first[0], first[1], first[2]);
    let body = format!("{}\n{}\n{}\n{prefixed}", first[0], first[1], first[2]);
    let response =
        parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::ThreeLine).unwrap();
    assert_eq!(response.records.len(), 1);
    assert_eq!(response.records[0].record_index, 2);
    assert_eq!(
        response.records[0].object_name.as_deref(),
        Some(first[0].trim())
    );
    assert_eq!(response.rejected.len(), 1);
    assert_eq!(response.rejected[0].record_index, 1);
    assert_eq!(response.rejected[0].line_number, Some(1));
    assert_eq!(
        response.rejected[0].raw,
        format!("{}\n{}\n{}\n", first[0], first[1], first[2])
    );
    assert_gp_byte_accounting(body.as_bytes(), &response);

    let pair = format!("{}\n{}", first[1], first[2]);
    let body = format!("{pair}\n\n{pair}");
    let response =
        parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::TwoLine).unwrap();
    assert_eq!(response.records.len(), 2);
    assert_eq!(response.records[0].record_index, 1);
    assert_eq!(response.records[1].record_index, 2);
    assert!(response.rejected.is_empty());
    assert!(response.records[1].raw.starts_with('\n'));
    assert_gp_byte_accounting(body.as_bytes(), &response);
}

#[test]
fn celestrak_tle_structure_reports_stray_and_incomplete_lines() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let tle = include_str!("fixtures/omm/25544.tle");
    let lines: Vec<&str> = tle.lines().collect();
    let two_line_with_stray = format!(
        "{}\n{}\nSTRAY\n{}\n{}",
        lines[1], lines[2], lines[1], lines[2]
    );
    let response =
        parse_celestrak_gp_response(two_line_with_stray.as_bytes(), CelestrakGpFormat::TwoLine)
            .unwrap();
    assert_eq!(response.rejected[0].line_number, Some(3));

    assert_eq!(
        response.rejected[0].reason,
        sidereon_core::data::CelestrakGpRejectionReason::Structural(
            sidereon_core::data::CelestrakGpStructuralError::UnexpectedContent
        )
    );

    let incomplete = format!("{}\n{}\n{}\nNEXT SAT", lines[0], lines[1], lines[2]);
    let response =
        parse_celestrak_gp_response(incomplete.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    assert_eq!(response.rejected[0].line_number, Some(4));
    assert_eq!(response.rejected[0].raw, "NEXT SAT");
    assert_eq!(
        response.rejected[0].reason,
        sidereon_core::data::CelestrakGpRejectionReason::Structural(
            sidereon_core::data::CelestrakGpStructuralError::IncompleteRecord
        )
    );
}

#[test]
fn celestrak_tle_framing_resynchronizes_after_one_rejected_run() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let lines: Vec<_> = include_str!("fixtures/omm/25544.tle").lines().collect();
    let pair = format!("{}\n{}", lines[1], lines[2]);
    let body = format!("{pair}\nSTRAY\n{pair}\n{pair}\n{pair}");
    let response =
        parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::TwoLine).unwrap();
    assert_eq!(response.records.len(), 4);
    assert_eq!(response.rejected.len(), 1);
    assert_eq!(response.rejected[0].record_index, 2);
    assert_eq!(response.rejected[0].line_number, Some(3));
    assert_eq!(response.rejected[0].raw, "STRAY\n");

    let record = format!("{}\n{}\n{}", lines[0], lines[1], lines[2]);
    let body = format!("{}\n\n{}\n{}", lines[0], record, record);
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    assert_eq!(response.records.len(), 2);
    assert_eq!(response.rejected.len(), 1);
    assert_eq!(response.rejected[0].record_index, 1);
    assert_eq!(response.rejected[0].line_number, Some(1));
}

#[test]
fn celestrak_tle_reader_attributes_line_two_format_and_field_errors() {
    use sidereon_core::data::{parse_celestrak_gp_response, CelestrakGpRejectionReason};
    let lines: Vec<_> = include_str!("fixtures/omm/25544.tle").lines().collect();
    let mut malformed_format = lines[2].to_string();
    malformed_format.replace_range(11..12, "X");
    let mut malformed_field = lines[2].to_string();
    malformed_field.replace_range(52..63, "ABCDEFGHIJK");
    for line2 in [malformed_format, malformed_field] {
        let body = format!("{}\n{}\n{line2}", lines[0], lines[1]);
        let response =
            parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
        assert_eq!(response.rejected[0].line_number, Some(3));
        assert!(matches!(
            response.rejected[0].reason,
            CelestrakGpRejectionReason::Tle(_)
        ));
    }
}

#[test]
fn celestrak_three_line_blank_names_are_absent() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let lines: Vec<_> = include_str!("fixtures/omm/25544.tle").lines().collect();
    for name_line in ["0", "0 "] {
        let body = format!("{name_line}\n{}\n{}", lines[1], lines[2]);
        let response =
            parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::ThreeLine).unwrap();
        assert_eq!(response.records[0].object_name, None);
    }
}

#[test]
fn celestrak_omm_rejections_use_parser_owned_exact_spans() {
    use sidereon_core::astro::omm::{encode_csv, parse_json_array};
    use sidereon_core::data::{parse_celestrak_gp_response, CelestrakGpRejectionReason};

    let json = include_str!("fixtures/omm/24876.json");
    let object = json
        .trim()
        .strip_prefix('[')
        .unwrap()
        .strip_suffix(']')
        .unwrap();
    let body = format!("[\r\n{object},\r\nnull,\r\n{object}\r\n]");
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Json).unwrap();
    assert_eq!(response.records.len(), 2);
    assert_eq!(response.rejected[0].record_index, 2);
    assert_eq!(response.rejected[0].line_number, Some(3));
    assert_eq!(response.rejected[0].raw, "null,\r\n");
    assert!(matches!(
        response.rejected[0].reason,
        CelestrakGpRejectionReason::Omm(_)
    ));

    let record = parse_json_array(json).unwrap().omms.remove(0);
    let csv = encode_csv(&[record.clone(), record]).unwrap();
    let split = csv.find('\n').unwrap() + 1;
    let body = format!("{}   \r\n{}", &csv[..split], &csv[split..]);
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Csv).unwrap();
    assert_eq!(response.records.len(), 2);
    assert_eq!(response.rejected[0].record_index, 1);
    assert_eq!(response.rejected[0].line_number, Some(2));
    assert_eq!(
        response.rejected[0].raw,
        format!("{}   \r\n", &csv[..split])
    );
}

#[test]
fn celestrak_all_formats_return_canonical_omm_records_with_names() {
    use sidereon_core::astro::omm::{
        encode_csv, encode_json, encode_kvn, encode_xml, parse_json_array, Omm,
    };
    use sidereon_core::data::parse_celestrak_gp_response;

    let json = include_str!("fixtures/omm/24876.json");
    let mut source = parse_json_array(json)
        .expect("source JSON")
        .omms
        .remove(0)
        .with_ccsds_header("2.0", "2026-06-16T05:00:00", "CELESTRAK")
        .expect("CCSDS header");
    let conventions =
        sidereon_core::astro::omm::parse_xml(include_str!("fixtures/omm/24876.xml")).unwrap();
    source.center_name = conventions.center_name;
    source.ref_frame = conventions.ref_frame;
    source.time_system = conventions.time_system;
    source.mean_element_theory = conventions.mean_element_theory;
    let tle = include_str!("fixtures/omm/24876.tle");
    let tle_lines: Vec<&str> = tle.lines().collect();
    let tle_body = format!("{}\n{}\n{}", tle_lines[0], tle_lines[1], tle_lines[2]);
    let three_line_body = format!("0 {}\n{}\n{}", tle_lines[0], tle_lines[1], tle_lines[2]);
    let two_line_body = format!("{}\n{}", tle_lines[1], tle_lines[2]);
    let kvn = encode_kvn(&source).expect("KVN");
    let xml = encode_xml(&source).expect("XML");
    let compact_json = encode_json(&source).expect("JSON");
    let pretty_json = compact_json.replace("},{", "},\n{");
    let csv = encode_csv(std::slice::from_ref(&source)).expect("CSV");
    let bodies: [(CelestrakGpFormat, &[u8]); 8] = [
        (CelestrakGpFormat::Tle, tle_body.as_bytes()),
        (CelestrakGpFormat::ThreeLine, three_line_body.as_bytes()),
        (CelestrakGpFormat::TwoLine, two_line_body.as_bytes()),
        (CelestrakGpFormat::Xml, xml.as_bytes()),
        (CelestrakGpFormat::Kvn, kvn.as_bytes()),
        (CelestrakGpFormat::Json, compact_json.as_bytes()),
        (CelestrakGpFormat::JsonPretty, pretty_json.as_bytes()),
        (CelestrakGpFormat::Csv, csv.as_bytes()),
    ];

    let records: Vec<Omm> = bodies
        .into_iter()
        .map(|(format, body)| {
            let mut parsed = parse_celestrak_gp_response(body, format).expect("GP response");
            assert_gp_byte_accounting(body, &parsed);
            assert_eq!(parsed.records.len(), 1);
            let terminated = format!("{}\n", String::from_utf8_lossy(body));
            let terminated_response = parse_celestrak_gp_response(terminated.as_bytes(), format)
                .expect("terminated response");
            assert_eq!(terminated_response.records.len(), 1, "{format:?}");
            assert_gp_byte_accounting(terminated.as_bytes(), &terminated_response);
            let crlf = String::from_utf8_lossy(body).replace('\n', "\r\n");
            let crlf_response =
                parse_celestrak_gp_response(crlf.as_bytes(), format).expect("CRLF response");
            assert_eq!(crlf_response.records.len(), 1, "{format:?}");
            assert_gp_byte_accounting(crlf.as_bytes(), &crlf_response);
            let surrounded_body = format!("\r\n\r\n{}\r\n\r\n", String::from_utf8_lossy(body));
            let surrounded = parse_celestrak_gp_response(surrounded_body.as_bytes(), format)
                .expect("surrounding blank lines");
            assert_eq!(surrounded.records.len(), 1, "{format:?}");
            assert!(surrounded.rejected.is_empty(), "{format:?}");
            assert_gp_byte_accounting(surrounded_body.as_bytes(), &surrounded);
            parsed.records.remove(0).to_omm().expect("record OMM")
        })
        .collect();
    for record in &records[..2] {
        assert_eq!(record.object_name, source.object_name);
    }
    assert_eq!(records[2].object_name, None);
    for record in &records[3..] {
        assert_eq!(record, &source);
        assert_eq!(record.object_name, source.object_name);
        assert_eq!(record.object_id, source.object_id);
        assert_eq!(record.originator, source.originator);
        assert_eq!(record.classification, source.classification);
    }
    // A TLE cannot supply the CCSDS version, creation date, originator,
    // message id, reference-frame epoch, spacecraft parameters, covariance,
    // user-defined parameters, or CCSDS comments. All fields it does state
    // agree with the same object's OMM record.
    for record in &records {
        assert_eq!(record.epoch, source.epoch);
        assert_eq!(record.object_id, source.object_id);
        assert_eq!(record.center_name, source.center_name);
        assert_eq!(record.ref_frame, source.ref_frame);
        assert_eq!(record.time_system, source.time_system);
        assert_eq!(record.mean_element_theory, source.mean_element_theory);
        assert_eq!(record.mean_motion, source.mean_motion);
        assert_eq!(record.norad_cat_id, source.norad_cat_id);
        assert_eq!(record.ephemeris_type, source.ephemeris_type);
        assert_eq!(record.classification_type, source.classification_type);
        assert_eq!(record.element_set_no, source.element_set_no);
        assert_eq!(record.rev_at_epoch, source.rev_at_epoch);
        assert_eq!(record.bstar, source.bstar);
        assert_eq!(record.mean_motion_dot, source.mean_motion_dot);
        assert_eq!(record.mean_motion_ddot, source.mean_motion_ddot);
        assert_eq!(record.eccentricity, source.eccentricity);
        assert_eq!(record.inclination_deg, source.inclination_deg);
        assert_eq!(record.ra_of_asc_node_deg, source.ra_of_asc_node_deg);
        assert_eq!(record.arg_of_pericenter_deg, source.arg_of_pericenter_deg);
        assert_eq!(record.mean_anomaly_deg, source.mean_anomaly_deg);
        record.to_element_set().expect("canonical OMM bridges");
    }
}

#[test]
fn celestrak_tle_payload_preserves_the_direct_initialization_path() {
    use sidereon_core::astro::sgp4::{MinutesSinceEpoch, Satellite};
    use sidereon_core::data::{parse_celestrak_gp_response, CelestrakGpPayload, CelestrakGpRecord};

    for fixture in [
        include_str!("fixtures/omm/25544.tle"),
        include_str!("fixtures/omm/24876.tle"),
        include_str!("fixtures/omm/28884.tle"),
    ] {
        let parsed =
            parse_celestrak_gp_response(fixture.as_bytes(), CelestrakGpFormat::Tle).unwrap();
        let record = &parsed.records[0];
        let CelestrakGpPayload::Tle(tle) = &record.payload else {
            panic!("TLE response lost its native payload")
        };
        let direct = Satellite::from_tle(&tle.line1, &tle.line2).unwrap();
        let retained = Satellite::from_elements(&record.to_element_set().unwrap()).unwrap();
        let direct_elements = sidereon_core::astro::tle::parse(tle.line1.trim(), tle.line2.trim())
            .unwrap()
            .elements
            .to_element_set()
            .unwrap();
        assert_eq!(record.to_element_set().unwrap(), direct_elements);
        assert_eq!(tle.line1, fixture.lines().nth(1).unwrap());
        assert_eq!(tle.line2, fixture.lines().nth(2).unwrap());
        assert!(tle.checksum_warnings.is_empty());
        assert_eq!(record.raw, fixture);
        for minutes in [0.0, 90.0, 1440.0] {
            assert_eq!(
                retained.propagate(MinutesSinceEpoch(minutes)).unwrap(),
                direct.propagate(MinutesSinceEpoch(minutes)).unwrap()
            );
        }
    }

    let fixture = include_str!("fixtures/omm/25544.tle");
    let parsed = parse_celestrak_gp_response(fixture.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    let mut ordinary = parsed.records[0].to_omm().unwrap();
    ordinary.inclination_deg = 10.0;
    assert_eq!(ordinary.to_element_set().unwrap().inclination_deg, 10.0);

    fn assert_public_shape(record: CelestrakGpRecord) -> CelestrakGpRecord {
        CelestrakGpRecord { ..record }
    }
    let _ = assert_public_shape(parsed.records[0].clone());

    let lines: Vec<_> = fixture.lines().collect();
    let mut line1 = lines[1].as_bytes()[..68].to_vec();
    line1[53..61].copy_from_slice(b" 01000-8");
    line1[44..52].copy_from_slice(b" 01000-8");
    let mut line1 = String::from_utf8(line1).unwrap();
    line1.push(char::from(
        b'0' + sidereon_core::astro::tle::line_checksum(&line1),
    ));
    let body = format!("LEADING ZERO\n{line1}\n{}", lines[2]);
    let parsed = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    let elements = parsed.records[0].to_element_set().unwrap();
    assert_eq!(elements.bstar.to_bits(), 1.0e-10_f64.to_bits());
    assert_eq!(elements.bstar.to_bits(), 0x3ddb_7cdf_d9d7_bdbb);
    assert_eq!(
        elements.mean_motion_double_dot.unwrap().to_bits(),
        1.0e-10_f64.to_bits()
    );
}

#[test]
fn celestrak_stations_fixture_retains_all_records() {
    use sidereon_core::data::parse_celestrak_gp_response;

    let body = include_bytes!("fixtures/celestrak/stations.tle");
    let response = parse_celestrak_gp_response(body, CelestrakGpFormat::Tle).unwrap();
    assert_eq!(response.records.len(), 31);
    assert!(response.rejected.is_empty());
    assert_eq!(response.records[0].record_index, 1);
    assert_eq!(response.records[30].record_index, 31);
    let source = std::str::from_utf8(body)
        .unwrap()
        .lines()
        .collect::<Vec<_>>();
    for (index, record) in response.records.iter().enumerate() {
        let expected_name = source[index * 3].trim();
        let expected =
            sidereon_core::astro::tle::parse(source[index * 3 + 1], source[index * 3 + 2]).unwrap();
        assert_eq!(record.object_name.as_deref(), Some(expected_name));
        let sidereon_core::data::CelestrakGpPayload::Tle(actual) = &record.payload else {
            panic!("station record is not a TLE payload")
        };
        assert_eq!(
            actual.elements.catalog_number,
            expected.elements.catalog_number
        );
    }
}

#[test]
fn celestrak_response_line_splitting_keeps_final_utf8_and_never_panics() {
    use sidereon_core::data::parse_celestrak_gp_response;

    for format in [
        CelestrakGpFormat::Tle,
        CelestrakGpFormat::ThreeLine,
        CelestrakGpFormat::TwoLine,
        CelestrakGpFormat::Xml,
        CelestrakGpFormat::Kvn,
        CelestrakGpFormat::Json,
        CelestrakGpFormat::JsonPretty,
        CelestrakGpFormat::Csv,
    ] {
        for body in [
            b"".as_slice(),
            b"\0",
            b"\r",
            b"\n\r",
            b"\xff\xfe",
            "ISS\né".as_bytes(),
            "é".as_bytes(),
            "A\rB\nC\n\rD\r\nE\0F".as_bytes(),
        ] {
            assert!(std::panic::catch_unwind(|| parse_celestrak_gp_response(body, format)).is_ok());
        }
    }
}

#[test]
fn celestrak_tle_unterminated_utf8_name_and_checksum_are_preserved() {
    use sidereon_core::data::{parse_celestrak_gp_response, CelestrakGpRejectionReason};
    let lines: Vec<_> = include_str!("fixtures/omm/25544.tle").lines().collect();
    let body = format!("ÉTOILE\n{}\n{}", lines[1], lines[2]);
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    assert_eq!(response.records.len(), 1);
    assert_eq!(response.records[0].object_name.as_deref(), Some("ÉTOILE"));
    assert_eq!(response.records[0].raw, body);

    let mut bad = lines[2].as_bytes().to_vec();
    bad[68] = if bad[68] == b'9' { b'0' } else { bad[68] + 1 };
    let bad = String::from_utf8(bad).unwrap();
    let body = format!("{}\n{}\n{bad}", lines[0], lines[1]);
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    assert!(response.records.is_empty());
    assert_eq!(response.rejected.len(), 1);
    assert_eq!(response.rejected[0].line_number, Some(3));
    assert_eq!(response.rejected[0].raw, body);
    assert!(matches!(
        response.rejected[0].reason,
        CelestrakGpRejectionReason::Tle(sidereon_core::astro::tle::TleError::ChecksumMismatch {
            line_label: "line 2",
            ..
        })
    ));
}

#[test]
fn celestrak_kvn_without_version_uses_the_kvn_reader() {
    use sidereon_core::astro::omm::{encode_kvn_lenient, parse_json_array};
    use sidereon_core::data::parse_celestrak_gp_response;

    let record = parse_json_array(include_str!("fixtures/omm/24876.json"))
        .unwrap()
        .omms
        .remove(0);
    let body = encode_kvn_lenient(&record).unwrap();
    let parsed = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(parsed.records.len(), 1);
    assert_eq!(parsed.records[0].to_omm().unwrap(), record);
    assert!(parsed.rejected.is_empty());

    let unterminated = body.trim_end_matches(['\r', '\n']);
    let parsed =
        parse_celestrak_gp_response(unterminated.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(parsed.records.len(), 1);
    assert!(parsed.rejected.is_empty());
}

#[test]
fn celestrak_kvn_splitter_handles_mixed_headers_and_exact_keywords() {
    use sidereon_core::astro::omm::{encode_kvn, parse_xml};
    use sidereon_core::data::parse_celestrak_gp_response;

    let source = parse_xml(include_str!("fixtures/omm/24876.xml"))
        .unwrap()
        .with_ccsds_header("2.0", "2026-06-16T05:00:00", "CELESTRAK")
        .unwrap();
    let versioned = encode_kvn(&source).unwrap();
    let headerless = versioned.lines().skip(1).collect::<Vec<_>>().join("\n") + "\n";
    let body = format!("{headerless}{versioned}");
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(response.records.len(), 2);
    assert!(response.rejected.is_empty());
    assert_eq!(response.records[0].record_index, 1);
    assert_eq!(response.records[0].line_number, Some(1));
    assert_eq!(response.records[0].raw, headerless);
    assert_eq!(response.records[1].record_index, 2);
    assert_eq!(response.records[1].raw, versioned);
    assert_gp_byte_accounting(body.as_bytes(), &response);

    let body = format!("CCSDS_OMM_VERSION = 9\n{versioned}");
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(response.records.len(), 1);
    assert_eq!(response.records[0].record_index, 2);
    assert_eq!(response.rejected.len(), 1);
    assert_eq!(response.rejected[0].record_index, 1);
    assert_eq!(response.rejected[0].line_number, Some(1));
    assert_eq!(response.rejected[0].raw, "CCSDS_OMM_VERSION = 9\n");
    assert_gp_byte_accounting(body.as_bytes(), &response);
}

#[test]
fn celestrak_line_endings_follow_the_ccsds_reader_rule() {
    use sidereon_core::data::parse_celestrak_gp_response;

    let tle = include_str!("fixtures/omm/25544.tle").trim_end();
    let tle_body = tle.replace('\n', "\r\r\n");
    let response =
        parse_celestrak_gp_response(tle_body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
    assert_eq!(response.records.len(), 1);
    assert!(response.rejected.is_empty());
    assert_gp_byte_accounting(tle_body.as_bytes(), &response);

    let kvn = include_str!("fixtures/omm/24876.kvn").trim_end();
    let kvn_body = kvn.replace('\n', "\r\r\n");
    let response =
        parse_celestrak_gp_response(kvn_body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(response.records.len(), 1);
    assert!(response.rejected.is_empty());
    assert_gp_byte_accounting(kvn_body.as_bytes(), &response);
}

#[test]
fn celestrak_non_omm_documents_are_response_errors() {
    use sidereon_core::data::parse_celestrak_gp_response;

    for (body, format) in [
        ("Service Unavailable", CelestrakGpFormat::Csv),
        ("<other/>", CelestrakGpFormat::Xml),
    ] {
        assert!(matches!(
            parse_celestrak_gp_response(body.as_bytes(), format),
            Err(DataCatalogError::InvalidCelestrakGpResponse { .. })
        ));
    }
    for (body, format) in [
        ("<ndm/>", CelestrakGpFormat::Xml),
        ("[]", CelestrakGpFormat::Json),
        ("[ ]", CelestrakGpFormat::JsonPretty),
        ("OBJECT_NAME,EPOCH,MEAN_MOTION\n", CelestrakGpFormat::Csv),
    ] {
        assert!(
            matches!(
                parse_celestrak_gp_response(body.as_bytes(), format),
                Err(DataCatalogError::CelestrakGpDataNotFound)
            ),
            "{format:?}: {body}"
        );
    }
}

#[test]
fn celestrak_short_line_one_remains_a_recognizable_attempt() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let lines = include_str!("fixtures/omm/25544.tle")
        .lines()
        .collect::<Vec<_>>();
    let mut bad = lines[2].as_bytes().to_vec();
    bad[68] = b'X';
    for length in 66..=68 {
        let body = format!(
            "{}\n{}\n{}",
            lines[0],
            &lines[1][..length],
            String::from_utf8(bad.clone()).unwrap()
        );
        let response =
            parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle).unwrap();
        assert!(response.records.is_empty());
        assert_eq!(response.rejected.len(), 1);
        assert_eq!(response.rejected[0].raw, body);
    }
}

#[test]
fn celestrak_invalid_response_excerpt_is_escaped_and_bounded() {
    use sidereon_core::data::parse_celestrak_gp_response;
    let body = format!("Service\nUnavailable\0{}", "x".repeat(1000));
    let excerpt = body.chars().take(160).collect::<String>();
    match parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Tle) {
        Err(DataCatalogError::InvalidCelestrakGpResponse { reason, .. }) => {
            assert!(reason.ends_with(&format!("{excerpt:?}")));
            assert!(!reason.contains(['\n', '\0']));
            assert!(reason.len() < 300);
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[test]
fn celestrak_omm_document_edges_use_parser_structure() {
    use sidereon_core::data::parse_celestrak_gp_response;

    let xml = include_str!("fixtures/omm/24876.xml");
    let with_comment = xml.replacen("<omm ", "<!-- <omm is comment text -->\n<omm ", 1);
    let response =
        parse_celestrak_gp_response(with_comment.as_bytes(), CelestrakGpFormat::Xml).unwrap();
    assert_eq!(response.records.len(), 1);
    assert!(response.rejected.is_empty());
    assert_gp_byte_accounting(with_comment.as_bytes(), &response);

    let namespaced = xml
        .replacen("<omm ", "<ndm:omm xmlns:ndm=\"urn:ccsds:ndm\" ", 1)
        .replacen("</omm>", "</ndm:omm>", 1);
    let response =
        parse_celestrak_gp_response(namespaced.as_bytes(), CelestrakGpFormat::Xml).unwrap();
    assert_eq!(response.records.len(), 1);
    assert!(response.rejected.is_empty());
    assert_gp_byte_accounting(namespaced.as_bytes(), &response);

    let start = xml.find("<omm ").unwrap();
    let end = xml.find("</omm>").unwrap() + "</omm>".len();
    let message = &xml[start..end];
    let broken = message.replace("<EPOCH>2026-06-16T04:54:23.504544</EPOCH>", "");
    let combined = format!("<ndm>{message}{broken}{message}</ndm>");
    let response =
        parse_celestrak_gp_response(combined.as_bytes(), CelestrakGpFormat::Xml).unwrap();
    assert_eq!(
        response
            .records
            .iter()
            .map(|record| record.record_index)
            .collect::<Vec<_>>(),
        vec![1, 3]
    );
    assert_eq!(response.rejected.len(), 1);
    assert_eq!(response.rejected[0].record_index, 2);
    assert_gp_byte_accounting(combined.as_bytes(), &response);

    let xml_blank = xml.replacen("</header>", "</header>\n\n", 1);
    let response =
        parse_celestrak_gp_response(xml_blank.as_bytes(), CelestrakGpFormat::Xml).unwrap();
    assert_eq!(response.records.len(), 1);
    assert!(response.rejected.is_empty());

    let json = include_str!("fixtures/omm/24876.json");
    let json_blank = json.replacen(',', ",\n\n", 1);
    let response =
        parse_celestrak_gp_response(json_blank.as_bytes(), CelestrakGpFormat::Json).unwrap();
    assert_eq!(response.records.len(), 1);
    assert!(response.rejected.is_empty());

    let csv = "OBJECT_NAME,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,BSTAR\nISS \"ZARYA\",2026-01-01T00:00:00,1,0,0,0,0,0,0";
    let response = parse_celestrak_gp_response(csv.as_bytes(), CelestrakGpFormat::Csv).unwrap();
    assert_eq!(response.records.len(), 1);
    assert!(response.rejected.is_empty());
    assert_eq!(response.records[0].record_index, 1);
    assert_eq!(response.records[0].raw, csv);
    assert_eq!(
        response.records[0].object_name.as_deref(),
        Some("ISS \"ZARYA\"")
    );
}

#[test]
fn celestrak_invalid_element_set_rejection_keeps_the_sgp4_error() {
    use sidereon_core::data::{
        parse_celestrak_gp_response, CelestrakGpRejectionReason, CelestrakGpStructuralError,
    };
    let body = include_str!("fixtures/omm/24876.json")
        .replace("\"MEAN_MOTION\":2.00563771", "\"MEAN_MOTION\":0.0");
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Json).unwrap();
    assert!(response.records.is_empty());
    assert_eq!(response.rejected.len(), 1);
    assert_eq!(
        response.rejected[0].reason,
        CelestrakGpRejectionReason::Structural(CelestrakGpStructuralError::InvalidElementSet(
            sidereon_core::astro::sgp4::Error::InvalidInput {
                field: "mean_motion",
                kind: sidereon_core::astro::sgp4::Sgp4InputErrorKind::NotPositive,
            }
        ))
    );
}

#[test]
fn celestrak_repository_fixtures_parse_through_the_response_boundary() {
    use sidereon_core::astro::omm::{parse_json_array, parse_kvn, parse_xml};
    use sidereon_core::data::parse_celestrak_gp_response;

    for (body, format, expected) in [
        (
            include_bytes!("fixtures/omm/24876.kvn").as_slice(),
            CelestrakGpFormat::Kvn,
            parse_kvn(include_str!("fixtures/omm/24876.kvn")).unwrap(),
        ),
        (
            include_bytes!("fixtures/omm/24876.xml").as_slice(),
            CelestrakGpFormat::Xml,
            parse_xml(include_str!("fixtures/omm/24876.xml")).unwrap(),
        ),
        (
            include_bytes!("fixtures/omm/24876.json").as_slice(),
            CelestrakGpFormat::Json,
            parse_json_array(include_str!("fixtures/omm/24876.json"))
                .unwrap()
                .omms
                .remove(0),
        ),
    ] {
        let response = parse_celestrak_gp_response(body, format).unwrap();
        assert_eq!(response.records.len(), 1, "{format:?}");
        assert!(response.rejected.is_empty(), "{format:?}");
        assert_eq!(
            response.records[0].to_omm().unwrap(),
            expected,
            "{format:?}"
        );
    }
}

#[test]
fn celestrak_whole_document_errors_use_absolute_positions() {
    use sidereon_core::data::parse_celestrak_gp_response;

    match parse_celestrak_gp_response(b"\n\n\nnot json", CelestrakGpFormat::Json) {
        Err(DataCatalogError::InvalidCelestrakGpResponse { line, column, .. }) => {
            assert_eq!(line, Some(4));
            assert_eq!(column, Some(2));
        }
        other => panic!("unexpected result: {other:?}"),
    }

    match parse_celestrak_gp_response(b"\r\r<ndm>&</ndm>", CelestrakGpFormat::Xml) {
        Err(DataCatalogError::InvalidCelestrakGpResponse { line, column, .. }) => {
            assert_eq!(line, Some(3));
            assert_eq!(column, Some(6));
        }
        other => panic!("unexpected result: {other:?}"),
    }
    match parse_celestrak_gp_response(b"42", CelestrakGpFormat::Json) {
        Err(DataCatalogError::InvalidCelestrakGpResponse { line, column, .. }) => {
            assert_eq!((line, column), (None, None));
        }
        other => panic!("unexpected result: {other:?}"),
    }

    for body in ["\n\n  <ndm><omm>", "<!DOCTYPE ndm><ndm/>"] {
        match parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Xml) {
            Err(DataCatalogError::InvalidCelestrakGpResponse { line, column, .. }) => {
                assert_eq!((line, column), (None, None), "{body:?}");
            }
            other => panic!("unexpected result for {body:?}: {other:?}"),
        }
    }
    match parse_celestrak_gp_response(b"<ndm>\r<x/>\n&</ndm>", CelestrakGpFormat::Xml) {
        Err(DataCatalogError::InvalidCelestrakGpResponse { line, column, .. }) => {
            assert_eq!((line, column), (Some(3), Some(1)));
        }
        other => panic!("unexpected XML result: {other:?}"),
    }
    for (body, expected_column) in [
        ("[{\"OBJECT_NAME\":\"é\"x}]", 20),
        ("[{\"OBJECT_NAME\":\"ééééé\"x}]", 24),
    ] {
        match parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Json) {
            Err(DataCatalogError::InvalidCelestrakGpResponse { line, column, .. }) => {
                assert_eq!((line, column), (Some(1), Some(expected_column)), "{body}");
            }
            other => panic!("unexpected JSON result: {other:?}"),
        }
    }
}

#[test]
fn celestrak_kvn_field_errors_use_absolute_lines() {
    use sidereon_core::data::parse_celestrak_gp_response;

    let body = format!(
        "\r\r{}",
        include_str!("fixtures/omm/24876.kvn").replace(
            "EPOCH          = 2026-06-16T04:54:23.504544",
            "EPOCH          = invalid"
        )
    );
    let epoch_offset = body.find("EPOCH          = invalid").unwrap();
    let expected = source_line(body.as_bytes(), epoch_offset);
    let response = parse_celestrak_gp_response(body.as_bytes(), CelestrakGpFormat::Kvn).unwrap();
    assert_eq!(response.records.len(), 0);
    assert_eq!(response.rejected.len(), 1);
    assert_eq!(response.rejected[0].record_index, 1);
    assert_eq!(response.rejected[0].line_number, Some(expected));
    assert_eq!(response.rejected[0].raw, body);
}

fn date(year: i32, month: u8, day: u8) -> ProductDate {
    ProductDate::new(year, month, day).expect("valid test date")
}

struct UnsupportedCadenceCase<'a> {
    center: AnalysisCenter,
    product_date: ProductDate,
    issue: Option<&'a str>,
    expected_samples: &'a [&'a str],
    rejected_sample: &'a str,
}

#[test]
fn final_sp3_urls_match_binding_catalog_examples() {
    let esa = mgex_sp3(AnalysisCenter::Esa, date(2020, 6, 24), None).expect("ESA SP3 product");
    assert_eq!(
        esa.canonical_filename().expect("filename"),
        "ESA0MGNFIN_20201760000_01D_05M_ORB.SP3"
    );
    assert_eq!(
        esa.archive_url().expect("url"),
        "https://navigation-office.esa.int/products/gnss-products/2111/ESA0MGNFIN_20201760000_01D_05M_ORB.SP3.gz"
    );

    let gfz = mgex_sp3(AnalysisCenter::Gfz, date(2020, 6, 24), None).expect("GFZ SP3 product");
    assert_eq!(
        gfz.canonical_filename().expect("filename"),
        "GFZ0OPSRAP_20201760000_01D_15M_ORB.SP3"
    );
    assert_eq!(
        gfz.archive_url().expect("url"),
        "https://isdc-data.gfz.de/gnss/products/rapid/w2111/GFZ0OPSRAP_20201760000_01D_15M_ORB.SP3.gz"
    );
}

#[test]
fn gfz_rapid_sp3_default_tracks_the_day_138_2021_cadence_transition() {
    let last_15m_date = date(2021, 5, 17);
    let first_5m_date = date(2021, 5, 18);
    assert_eq!(last_15m_date.day_of_year(), 137);
    assert_eq!(first_5m_date.day_of_year(), 138);
    assert_eq!(last_15m_date.gps_week(), Ok(2158));
    assert_eq!(first_5m_date.gps_week(), Ok(2158));

    assert_eq!(
        default_sample(AnalysisCenter::Gfz, ProductType::Sp3),
        Ok("05M")
    );
    assert_eq!(
        default_sample_for_date(AnalysisCenter::Gfz, ProductType::Sp3, last_15m_date),
        Ok("15M")
    );
    assert_eq!(
        default_sample_for_date(AnalysisCenter::Gfz, ProductType::Sp3, first_5m_date),
        Ok("05M")
    );

    let legacy = mgex_sp3(AnalysisCenter::Gfz, last_15m_date, None).expect("last 15M product");
    assert_eq!(
        legacy.canonical_filename().expect("legacy filename"),
        "GFZ0OPSRAP_20211370000_01D_15M_ORB.SP3"
    );
    assert_eq!(
        legacy.archive_url().expect("legacy URL"),
        "https://isdc-data.gfz.de/gnss/products/rapid/w2158/GFZ0OPSRAP_20211370000_01D_15M_ORB.SP3.gz"
    );

    let transition = mgex_sp3(AnalysisCenter::Gfz, first_5m_date, None).expect("first 5M product");
    assert_eq!(
        transition
            .canonical_filename()
            .expect("transition filename"),
        "GFZ0OPSRAP_20211380000_01D_05M_ORB.SP3"
    );
    assert_eq!(
        transition.archive_url().expect("transition URL"),
        "https://isdc-data.gfz.de/gnss/products/rapid/w2158/GFZ0OPSRAP_20211380000_01D_05M_ORB.SP3.gz"
    );
}

#[test]
fn gfz_rapid_sp3_current_default_resolves_the_published_five_minute_url() {
    let current_date = date(2026, 7, 19);
    let current = mgex_sp3(AnalysisCenter::Gfz, current_date, None).expect("current GFZ rapid");

    assert_eq!(
        default_sample_for_date(AnalysisCenter::Gfz, ProductType::Sp3, current_date),
        Ok("05M")
    );
    assert_eq!(
        current.canonical_filename().expect("current filename"),
        "GFZ0OPSRAP_20262000000_01D_05M_ORB.SP3"
    );
    assert_eq!(
        current.archive_url().expect("current URL"),
        "https://isdc-data.gfz.de/gnss/products/rapid/w2428/GFZ0OPSRAP_20262000000_01D_05M_ORB.SP3.gz"
    );

    assert_eq!(
        default_sample_for_date(AnalysisCenter::Gfz, ProductType::Clk, current_date),
        Ok("30S")
    );
}

#[test]
fn igs_final_sp3_derivation_respects_the_week_2238_naming_boundary() {
    for day_of_week in 0..=6 {
        let product_date = ProductDate::from_gps_week_day(2237, day_of_week).expect("legacy date");
        let product = mgex_sp3(AnalysisCenter::Igs, product_date, None).expect("legacy IGS final");
        assert_eq!(
            product.canonical_filename().expect("legacy filename"),
            format!("igs2237{day_of_week}.sp3")
        );
        let identity = product.identity().expect("legacy identity");
        assert_eq!(identity.publisher, ProductPublisher::Igs);
        assert_eq!(identity.solution, SolutionClass::Final);
        assert_eq!(identity.issue.as_deref(), Some("0000"));
        let cddis = product
            .distribution_location(DistributionSource::NasaCddis)
            .expect("legacy CDDIS location");
        assert_eq!(cddis.compression, ArchiveCompression::UnixCompress);
        assert_eq!(
            cddis.original_url.as_deref(),
            Some(format!(
                "https://cddis.nasa.gov/archive/gnss/products/2237/igs2237{day_of_week}.sp3.Z"
            ))
            .as_deref()
        );
        assert_eq!(
            product.distribution_location(DistributionSource::Direct),
            Err(DataCatalogError::UnsupportedDistributionEra {
                source: DistributionSource::Direct,
                center: AnalysisCenter::Igs,
                product_type: ProductType::Sp3,
                date: product_date,
            })
        );
    }

    let current_date = ProductDate::from_gps_week_day(2238, 0).expect("transition date");
    assert_eq!(current_date, date(2022, 11, 27));
    let current = mgex_sp3(AnalysisCenter::Igs, current_date, None).expect("current IGS final");
    assert_eq!(
        current.canonical_filename().expect("current filename"),
        "IGS0OPSFIN_20223310000_01D_15M_ORB.SP3"
    );
    assert_eq!(
        current.archive_url().expect("current BKG URL"),
        "https://igs.bkg.bund.de/root_ftp/IGS/products/2238/\
IGS0OPSFIN_20223310000_01D_15M_ORB.SP3.gz"
    );
    let cddis = current
        .distribution_location(DistributionSource::NasaCddis)
        .expect("current CDDIS location");
    assert_eq!(cddis.compression, ArchiveCompression::Gzip);
    assert_eq!(
        cddis.original_url.as_deref(),
        Some(
            "https://cddis.nasa.gov/archive/gnss/products/2238/\
IGS0OPSFIN_20223310000_01D_15M_ORB.SP3.gz"
        )
    );
}

#[test]
fn igs_final_sp3_starts_at_week_0730_and_cddis_week_directories_are_padded() {
    let before_start = ProductDate::from_gps_week_day(729, 6).expect("pre-IGS date");
    assert_eq!(before_start, date(1994, 1, 1));
    assert_eq!(
        mgex_sp3(AnalysisCenter::Igs, before_start, None),
        Err(DataCatalogError::UnsupportedProductEra {
            center: AnalysisCenter::Igs,
            product_type: ProductType::Sp3,
            date: before_start,
        })
    );

    // The lower bound applies to the combined final orbit family only; the
    // existing IGS broadcast-navigation catalog behavior remains unchanged.
    assert!(mgex_nav(AnalysisCenter::Igs, before_start, None).is_ok());

    let first_date = ProductDate::from_gps_week_day(730, 0).expect("first IGS final date");
    assert_eq!(first_date, date(1994, 1, 2));
    let first = mgex_sp3(AnalysisCenter::Igs, first_date, None).expect("first IGS final");
    assert_eq!(
        first.canonical_filename().expect("first filename"),
        "igs07300.sp3"
    );
    assert_eq!(
        first
            .distribution_location(DistributionSource::NasaCddis)
            .expect("first CDDIS location")
            .original_url
            .as_deref(),
        Some("https://cddis.nasa.gov/archive/gnss/products/0730/igs07300.sp3.Z")
    );

    let week_999_date = ProductDate::from_gps_week_day(999, 0).expect("week 999 date");
    let week_999 = mgex_sp3(AnalysisCenter::Igs, week_999_date, None).expect("week 999 IGS final");
    assert_eq!(
        week_999
            .distribution_location(DistributionSource::NasaCddis)
            .expect("week 999 CDDIS location")
            .original_url
            .as_deref(),
        Some("https://cddis.nasa.gov/archive/gnss/products/0999/igs09990.sp3.Z")
    );
}

#[test]
fn cataloged_sp3_series_enforce_their_first_published_date() {
    let cases = [
        (
            AnalysisCenter::Esa,
            date(2014, 1, 4),
            date(2014, 1, 5),
            None,
            "https://navigation-office.esa.int/products/gnss-products/1774/\
ESA0MGNFIN_20140050000_01D_05M_ORB.SP3.gz",
        ),
        (
            AnalysisCenter::Gfz,
            date(2020, 5, 12),
            date(2020, 5, 13),
            None,
            "https://isdc-data.gfz.de/gnss/products/rapid/w2105/\
GFZ0OPSRAP_20201340000_01D_15M_ORB.SP3.gz",
        ),
        (
            AnalysisCenter::IgsUlt,
            date(2022, 11, 26),
            date(2022, 11, 27),
            Some("0000"),
            "https://igs.bkg.bund.de/root_ftp/IGS/products/2238/\
IGS0OPSULT_20223310000_02D_15M_ORB.SP3.gz",
        ),
        (
            AnalysisCenter::EsaUlt,
            date(2022, 10, 3),
            date(2022, 10, 4),
            Some("0000"),
            "https://navigation-office.esa.int/products/gnss-products/2230/\
ESA0OPSULT_20222770000_02D_15M_ORB.SP3.gz",
        ),
        (
            AnalysisCenter::GfzUlt,
            date(2020, 10, 5),
            date(2020, 10, 6),
            Some("0000"),
            "https://isdc-data.gfz.de/gnss/products/ultra/w2126/\
GFZ0OPSULT_20202800000_02D_15M_ORB.SP3.gz",
        ),
    ];

    for (center, before, first, issue, first_url) in cases {
        assert_eq!(
            sidereon_core::data::product(center, ProductType::Sp3, before, None, issue),
            Err(DataCatalogError::UnsupportedProductEra {
                center,
                product_type: ProductType::Sp3,
                date: before,
            })
        );
        assert_eq!(
            sidereon_core::data::product(center, ProductType::Sp3, first, None, issue)
                .expect("first product")
                .archive_url()
                .expect("first direct URL"),
            first_url
        );
    }

    let last_pretransition =
        ProductDate::from_gps_week_day(2237, 6).expect("last pre-transition date");
    assert_eq!(
        ops_ultra_sp3(
            AnalysisCenter::CodUlt,
            last_pretransition,
            None,
            Some("0000")
        ),
        Err(DataCatalogError::UnsupportedProductEra {
            center: AnalysisCenter::CodUlt,
            product_type: ProductType::Sp3,
            date: last_pretransition,
        })
    );
    let first_long_date = ProductDate::from_gps_week_day(2238, 0).expect("week 2238");
    assert_eq!(
        ops_ultra_sp3(AnalysisCenter::CodUlt, first_long_date, None, Some("0000"))
            .expect("first modeled CODE ultra product")
            .canonical_filename()
            .expect("CODE ultra filename"),
        "COD0OPSULT_20223310000_01D_05M_ORB.SP3"
    );
}

#[test]
fn cataloged_clock_series_share_their_verified_orbit_family_floors() {
    for (center, before, first, first_url) in [
        (
            AnalysisCenter::Esa,
            date(2014, 1, 4),
            date(2014, 1, 5),
            "https://navigation-office.esa.int/products/gnss-products/1774/\
ESA0MGNFIN_20140050000_01D_30S_CLK.CLK.gz",
        ),
        (
            AnalysisCenter::Gfz,
            date(2020, 5, 12),
            date(2020, 5, 13),
            "https://isdc-data.gfz.de/gnss/products/rapid/w2105/\
GFZ0OPSRAP_20201340000_01D_30S_CLK.CLK.gz",
        ),
    ] {
        assert_eq!(
            mgex_clk(center, before, None),
            Err(DataCatalogError::UnsupportedProductEra {
                center,
                product_type: ProductType::Clk,
                date: before,
            })
        );
        assert_eq!(
            mgex_clk(center, first, None)
                .expect("first clock product")
                .archive_url()
                .expect("first direct clock URL"),
            first_url
        );
    }
}

#[test]
fn ultra_issue_candidates_stop_at_each_product_series_floor() {
    for (center, before, first) in [
        (
            AnalysisCenter::IgsUlt,
            date(2022, 11, 26),
            date(2022, 11, 27),
        ),
        (AnalysisCenter::EsaUlt, date(2022, 10, 3), date(2022, 10, 4)),
        (AnalysisCenter::GfzUlt, date(2020, 10, 5), date(2020, 10, 6)),
    ] {
        let target = ProductDateTime::new(first, 1, 0, 0).expect("target on first day");
        let candidates = ultra_issue_candidates(center, target).expect("first-day candidates");
        assert_eq!(
            candidates,
            vec![UltraIssue::new(first, "0000").expect("first issue")]
        );

        let before_target = ProductDateTime::new(before, 23, 59, 0).expect("pre-floor target");
        assert_eq!(
            ultra_issue_candidates(center, before_target),
            Err(DataCatalogError::UnsupportedProductEra {
                center,
                product_type: ProductType::Sp3,
                date: before,
            })
        );
    }
}

#[test]
fn cddis_rejects_pretransition_long_sp3_names_but_keeps_igs_legacy() {
    let last_legacy_date = ProductDate::from_gps_week_day(2237, 0).expect("week 2237");
    let long_name_identities = [
        mgex_sp3(AnalysisCenter::Esa, last_legacy_date, None)
            .expect("valid direct ESA product")
            .identity()
            .expect("ESA identity"),
        mgex_sp3(AnalysisCenter::Gfz, last_legacy_date, None)
            .expect("valid direct GFZ product")
            .identity()
            .expect("GFZ identity"),
        ops_ultra_sp3(AnalysisCenter::EsaUlt, last_legacy_date, None, Some("0000"))
            .expect("valid direct ESA ultra product")
            .identity()
            .expect("ESA ultra identity"),
        ops_ultra_sp3(AnalysisCenter::GfzUlt, last_legacy_date, None, Some("0000"))
            .expect("valid direct GFZ ultra product")
            .identity()
            .expect("GFZ ultra identity"),
    ];
    for identity in long_name_identities {
        let expected = DataCatalogError::UnsupportedDistributionEra {
            source: DistributionSource::NasaCddis,
            center: identity.analysis_center,
            product_type: ProductType::Sp3,
            date: last_legacy_date,
        };
        assert_eq!(cddis_archive_url(&identity), Err(expected.clone()));
        assert_eq!(
            distribution_location_for_identity(&identity, DistributionSource::NasaCddis),
            Err(expected)
        );
    }

    let legacy_igs = mgex_sp3(AnalysisCenter::Igs, last_legacy_date, None)
        .expect("IGS legacy product")
        .identity()
        .expect("IGS legacy identity");
    assert_eq!(
        cddis_archive_url(&legacy_igs).expect("legacy CDDIS URL"),
        "https://cddis.nasa.gov/archive/gnss/products/2237/igs22370.sp3.Z"
    );

    let first_long_date = ProductDate::from_gps_week_day(2238, 0).expect("week 2238");
    let igs_long = mgex_sp3(AnalysisCenter::Igs, first_long_date, None)
        .expect("first IGS long-name date")
        .identity()
        .expect("IGS identity");
    assert_eq!(
        cddis_archive_url(&igs_long).expect("long-name CDDIS URL"),
        "https://cddis.nasa.gov/archive/gnss/products/2238/\
IGS0OPSFIN_20223310000_01D_15M_ORB.SP3.gz"
    );
}

#[test]
fn igs_product_solution_class_is_family_aware_and_preserves_legacy_api() {
    assert_eq!(
        AnalysisCenter::Igs.solution_class(),
        SolutionClass::Broadcast
    );
    assert_eq!(
        product_solution_class(AnalysisCenter::Igs, ProductType::Nav),
        Ok(SolutionClass::Broadcast)
    );
    assert_eq!(
        product_solution_class(AnalysisCenter::Igs, ProductType::Sp3),
        Ok(SolutionClass::Final)
    );
    assert_eq!(
        product_solution_class(AnalysisCenter::Igs, ProductType::Clk),
        Err(DataCatalogError::UnsupportedProduct {
            center: AnalysisCenter::Igs,
            product_type: ProductType::Clk,
        })
    );
}

#[test]
fn pretransition_igs_long_trial_is_not_an_alias_for_the_legacy_final() {
    let product =
        mgex_sp3(AnalysisCenter::Igs, date(2022, 11, 17), None).expect("legacy operational final");
    let mut identity = product.identity().expect("legacy identity");
    identity.official_filename = "IGS0OPSFIN_20223210000_01D_15M_ORB.SP3".to_string();
    assert_eq!(
        identity.validate(),
        Err(DataCatalogError::InconsistentProductIdentity {
            field: "official_filename",
        })
    );
}

#[test]
fn caller_identity_cannot_invent_an_unpublished_daily_issue() {
    let mut identity = mgex_sp3(AnalysisCenter::Igs, date(2026, 4, 30), None)
        .expect("IGS final")
        .identity()
        .expect("identity");
    identity.issue = Some("1200".to_string());
    identity.official_filename = "IGS0OPSFIN_20261201200_01D_15M_ORB.SP3".to_string();
    assert_eq!(
        identity.validate(),
        Err(DataCatalogError::InconsistentProductIdentity { field: "issue" })
    );
}

#[test]
fn igs_final_catalog_rejects_unpublished_span_and_cadence_variants() {
    let product_date = date(2026, 4, 30);
    assert_eq!(
        mgex_sp3(AnalysisCenter::Igs, product_date, Some("05M")),
        Err(DataCatalogError::UnsupportedSample {
            center: AnalysisCenter::Igs,
            product_type: ProductType::Sp3,
            sample: "05M".to_string(),
        })
    );

    let mut identity = mgex_sp3(AnalysisCenter::Igs, product_date, None)
        .expect("IGS final")
        .identity()
        .expect("identity");
    identity.span = "02D".to_string();
    identity.official_filename = "IGS0OPSFIN_20261200000_02D_15M_ORB.SP3".to_string();
    assert_eq!(
        identity.validate(),
        Err(DataCatalogError::InconsistentProductIdentity { field: "span" })
    );
}

#[test]
fn period_token_syntax_is_distinct_from_cataloged_publication_support() {
    let product_date = date(2026, 4, 30);
    for sample in ["60S", "60M", "24H"] {
        assert_eq!(
            mgex_sp3(AnalysisCenter::Esa, product_date, Some(sample)),
            Err(DataCatalogError::InvalidSample(sample.to_string()))
        );
    }
    for sample in ["07D", "12L"] {
        assert_eq!(
            mgex_sp3(AnalysisCenter::Esa, product_date, Some(sample)),
            Err(DataCatalogError::UnsupportedSample {
                center: AnalysisCenter::Esa,
                product_type: ProductType::Sp3,
                sample: sample.to_string(),
            }),
            "a valid period spelling is not evidence ESA publishes that cadence",
        );
    }

    assert!(mgex_clk(AnalysisCenter::Cod, product_date, Some("30S")).is_ok());
    assert!(mgex_sp3(AnalysisCenter::Cod, product_date, Some("05M")).is_ok());
    assert!(mgex_ionex(AnalysisCenter::Cod, product_date, Some("01H")).is_ok());
    assert!(mgex_nav(AnalysisCenter::Igs, product_date, Some("01D")).is_ok());
}

#[test]
fn code_https_routes_are_verified_per_current_product_family() {
    let product_date = date(2026, 4, 30);
    assert_eq!(
        mgex_sp3(AnalysisCenter::Cod, product_date, None)
            .expect("CODE MGEX SP3")
            .archive_url()
            .expect("SP3 URL"),
        "https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2026/\
COD0MGXFIN_20261200000_01D_05M_ORB.SP3.gz"
    );
    assert_eq!(
        mgex_clk(AnalysisCenter::Cod, product_date, None)
            .expect("CODE MGEX clock")
            .archive_url()
            .expect("clock URL"),
        "https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2026/\
COD0MGXFIN_20261200000_01D_30S_CLK.CLK.gz"
    );
    assert_eq!(
        mgex_ionex(AnalysisCenter::Cod, product_date, None)
            .expect("CODE final IONEX")
            .archive_url()
            .expect("IONEX URL"),
        "https://www.aiub.unibe.ch/download/CODE/2026/\
COD0OPSFIN_20261200000_01D_01H_GIM.INX.gz"
    );
    assert_eq!(
        rapid_ionex(product_date, None)
            .expect("CODE rapid IONEX")
            .archive_url()
            .expect("rapid URL"),
        "https://www.aiub.unibe.ch/download/CODE/\
COD0OPSRAP_20261200000_01D_01H_GIM.INX.gz"
    );

    for center in [AnalysisCenter::Cod, AnalysisCenter::CodRap] {
        let entry = catalog()
            .iter()
            .find(|entry| entry.center == center)
            .expect("CODE catalog entry");
        assert_eq!(entry.protocol, ArchiveProtocol::Https);
        assert_eq!(entry.host, "www.aiub.unibe.ch");
        assert_eq!(entry.root_url, "https://www.aiub.unibe.ch/download");
    }
}

/// Before GPS week 2238 AIUB publishes CODE's final lines under short names
/// (AIUB_AFTP.TXT): the MGEX orbits and clocks as `COM<week><day>.EPH.Z` and
/// `.CLK.Z` under `CODE_MGEX/CODE/<year>`, the final IONEX as
/// `CODG<day-of-year>0.<yy>I.Z` under `CODE/<year>`. The last short-name day
/// is 2022-11-26 (week 2237 day 6); the long names start the next day. The
/// objects are in the recorded AIUB listing.
#[test]
fn code_pretransition_dates_take_aiub_short_names() {
    let last = date(2022, 11, 26);
    let cases = [
        (
            mgex_sp3(AnalysisCenter::Cod, last, None).expect("CODE MGEX SP3"),
            "COM22376.EPH",
            "https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2022/COM22376.EPH.Z",
            "05M",
            ProductCampaign::MultiGnssExperiment,
        ),
        (
            mgex_clk(AnalysisCenter::Cod, last, None).expect("CODE MGEX clock"),
            "COM22376.CLK",
            "https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2022/COM22376.CLK.Z",
            "30S",
            ProductCampaign::MultiGnssExperiment,
        ),
        (
            mgex_ionex(AnalysisCenter::Cod, last, None).expect("CODE final IONEX"),
            "CODG3300.22I",
            "https://www.aiub.unibe.ch/download/CODE/2022/CODG3300.22I.Z",
            "01H",
            ProductCampaign::Operational,
        ),
    ];
    let listed: Vec<String> =
        parse_archive_listing(&listing_fixture("aiub-code-legacy-20260923.csv"))
            .expect("recognized listing")
            .into_iter()
            .map(|object| object.path)
            .collect();
    for (product, filename, url, sample, campaign) in cases {
        assert_eq!(product.canonical_filename().expect("filename"), filename);
        assert_eq!(product.archive_url().expect("URL"), url);
        let identity = product.identity().expect("identity");
        identity.validate().expect("valid identity");
        assert_eq!(identity.official_filename, filename);
        assert_eq!(identity.sample, sample);
        assert_eq!(identity.span, "01D");
        assert_eq!(identity.issue.as_deref(), Some("0000"));
        assert_eq!(identity.version, 0);
        assert_eq!(identity.publisher, ProductPublisher::Code);
        assert_eq!(identity.solution, SolutionClass::Final);
        assert_eq!(identity.campaign, campaign);
        let direct = distribution_location_for_identity(&identity, DistributionSource::Direct)
            .expect("direct AIUB location");
        assert_eq!(direct.original_url.as_deref(), Some(url));
        assert_eq!(direct.archive_filename, format!("{filename}.Z"));
        assert_eq!(direct.compression, ArchiveCompression::UnixCompress);
        let path = url
            .strip_prefix("https://www.aiub.unibe.ch/download/")
            .expect("AIUB path");
        assert!(
            listed.iter().any(|listed| listed == path),
            "{path} is listed"
        );
        // No CDDIS mapping is cataloged for AIUB's short names.
        assert!(
            distribution_location_for_identity(&identity, DistributionSource::NasaCddis).is_err()
        );
    }

    // The next day takes the long names.
    let first_long = date(2022, 11, 27);
    assert_eq!(
        mgex_sp3(AnalysisCenter::Cod, first_long, None)
            .expect("CODE MGEX SP3")
            .canonical_filename()
            .expect("filename"),
        "COD0MGXFIN_20223310000_01D_05M_ORB.SP3"
    );
    assert_eq!(
        mgex_ionex(AnalysisCenter::Cod, first_long, None)
            .expect("CODE final IONEX")
            .canonical_filename()
            .expect("filename"),
        "COD0OPSFIN_20223310000_01D_01H_GIM.INX"
    );
}

/// A short-name identity is the product line's: a long name, another campaign
/// or a sampling AIUB did not publish that day is refused.
#[test]
fn code_short_name_identity_rejects_inconsistent_fields() {
    let identity = mgex_sp3(AnalysisCenter::Cod, date(2020, 6, 1), None)
        .expect("CODE MGEX SP3")
        .identity()
        .expect("identity");
    assert_eq!(identity.official_filename, "COM21081.EPH");

    let mut long_name = identity.clone();
    long_name.official_filename = "COD0MGXFIN_20201530000_01D_05M_ORB.SP3".to_string();
    assert_eq!(
        long_name.validate(),
        Err(DataCatalogError::InconsistentProductIdentity {
            field: "official_filename",
        })
    );
    let mut campaign = identity.clone();
    campaign.campaign = ProductCampaign::Operational;
    assert_eq!(
        campaign.validate(),
        Err(DataCatalogError::InconsistentProductIdentity {
            field: "legacy_code_final",
        })
    );
    let mut sample = identity;
    sample.sample = "15M".to_string();
    assert_eq!(
        sample.validate(),
        Err(DataCatalogError::UnsupportedSample {
            center: AnalysisCenter::Cod,
            product_type: ProductType::Sp3,
            sample: "15M".to_string(),
        })
    );
}

/// The short-name series start where AIUB's listing starts them: the MGEX
/// orbits and clocks on 2014-01-01 (GPS week 1773 day 3), the final IONEX on
/// 1995-01-01. Earlier dates have no product.
#[test]
fn code_short_name_series_start_at_their_first_listed_day() {
    for (product_type, before, first) in [
        (ProductType::Sp3, date(2013, 12, 31), date(2014, 1, 1)),
        (ProductType::Clk, date(2013, 12, 31), date(2014, 1, 1)),
        (ProductType::Ionex, date(1994, 12, 31), date(1995, 1, 1)),
    ] {
        assert_eq!(
            product(AnalysisCenter::Cod, product_type, before, None, None),
            Err(DataCatalogError::UnsupportedProductEra {
                center: AnalysisCenter::Cod,
                product_type,
                date: before,
            })
        );
        assert!(product(AnalysisCenter::Cod, product_type, first, None, None).is_ok());
    }
    assert_eq!(
        canonical_filename(
            AnalysisCenter::Cod,
            ProductType::Sp3,
            date(2014, 1, 1),
            None,
            None
        ),
        Ok("COM17733.EPH".to_string())
    );
    assert_eq!(
        canonical_filename(
            AnalysisCenter::Cod,
            ProductType::Ionex,
            date(1995, 1, 1),
            None,
            None
        ),
        Ok("CODG0010.95I".to_string())
    );
    assert_eq!(
        canonical_filename(
            AnalysisCenter::Cod,
            ProductType::Ionex,
            date(2000, 12, 31),
            None,
            None
        ),
        Ok("CODG3660.00I".to_string())
    );
}

/// Sampling of the short-name series, from the header of every file AIUB
/// lists: SP3 interval 900 s through 2017-08-05 and 300 s from 2017-08-06;
/// satellite clocks every 300 s through 2017-08-12 and every 30 s from
/// 2017-08-13; IONEX map interval one day, two hours, one day again, two
/// hours, then one hour from 2014-10-19.
#[test]
fn code_short_name_sampling_follows_the_published_series() {
    let cases = [
        (ProductType::Sp3, date(2014, 1, 1), "15M"),
        (ProductType::Sp3, date(2017, 8, 5), "15M"),
        (ProductType::Sp3, date(2017, 8, 6), "05M"),
        (ProductType::Sp3, date(2022, 11, 26), "05M"),
        (ProductType::Clk, date(2014, 1, 1), "05M"),
        (ProductType::Clk, date(2017, 8, 12), "05M"),
        (ProductType::Clk, date(2017, 8, 13), "30S"),
        (ProductType::Ionex, date(1995, 1, 1), "01D"),
        (ProductType::Ionex, date(1997, 2, 1), "01D"),
        (ProductType::Ionex, date(1997, 2, 2), "02H"),
        (ProductType::Ionex, date(1997, 2, 23), "02H"),
        (ProductType::Ionex, date(1997, 2, 24), "01D"),
        (ProductType::Ionex, date(1998, 3, 27), "01D"),
        (ProductType::Ionex, date(1998, 3, 28), "02H"),
        (ProductType::Ionex, date(2014, 10, 18), "02H"),
        (ProductType::Ionex, date(2014, 10, 19), "01H"),
        (ProductType::Ionex, date(2022, 11, 26), "01H"),
    ];
    for (product_type, product_date, sample) in cases {
        assert_eq!(
            default_sample_for_date(AnalysisCenter::Cod, product_type, product_date),
            Ok(sample),
            "{product_type} {product_date:?}"
        );
        assert_eq!(
            supported_samples(AnalysisCenter::Cod, product_type, product_date, None),
            Ok(&[sample][..]),
            "{product_type} {product_date:?}"
        );
        let spec = product(AnalysisCenter::Cod, product_type, product_date, None, None)
            .expect("short-name product");
        assert_eq!(spec.identity().expect("identity").sample, sample);
    }
    assert_eq!(
        mgex_clk(AnalysisCenter::Cod, date(2016, 1, 1), Some("30S")),
        Err(DataCatalogError::UnsupportedSample {
            center: AnalysisCenter::Cod,
            product_type: ProductType::Clk,
            sample: "30S".to_string(),
        })
    );
}

/// AIUB's short names repeat across its tree: the Bernese-format clock file
/// `CODE_MGEX/BSWUSER52/2022/COM22376.CLK.Z` has the clock product's name. A
/// whole-tree listing resolves the clock product only at its own path.
#[test]
fn code_short_name_resolution_requires_the_product_directory() {
    let objects = parse_archive_listing(&listing_fixture("aiub-code-legacy-20260923.csv"))
        .expect("recognized listing");
    let candidates =
        vec![mgex_clk(AnalysisCenter::Cod, date(2022, 11, 26), None).expect("CODE MGEX clock")];
    assert_eq!(
        resolve_first_published(&candidates, &objects).expect("resolvable"),
        Some(0)
    );
    let without_product: Vec<_> = objects
        .into_iter()
        .filter(|object| object.path != "CODE_MGEX/CODE/2022/COM22376.CLK.Z")
        .collect();
    assert!(without_product
        .iter()
        .any(|object| object.path == "CODE_MGEX/BSWUSER52/2022/COM22376.CLK.Z"));
    assert_eq!(
        resolve_first_published(&candidates, &without_product).expect("resolvable"),
        None,
        "the Bernese-format clock file is not the clock product"
    );
}

#[test]
fn ionex_urls_match_binding_catalog_examples() {
    let esa = mgex_ionex(AnalysisCenter::Esa, date(2024, 6, 24), None).expect("ESA IONEX product");
    assert_eq!(
        esa.canonical_filename().expect("filename"),
        "ESA0OPSFIN_20241760000_01D_02H_GIM.INX"
    );
    assert_eq!(
        esa.archive_url().expect("url"),
        "https://navigation-office.esa.int/products/gnss-products/2320/ESA0OPSFIN_20241760000_01D_02H_GIM.INX.gz"
    );

    let rapid = rapid_ionex(date(2026, 6, 13), None).expect("rapid IONEX product");
    assert_eq!(
        rapid.canonical_filename().expect("filename"),
        "COD0OPSRAP_20261640000_01D_01H_GIM.INX"
    );
    assert_eq!(
        rapid.archive_url().expect("url"),
        "https://www.aiub.unibe.ch/download/CODE/COD0OPSRAP_20261640000_01D_01H_GIM.INX.gz"
    );
}

#[test]
fn product_identity_is_independent_of_distributor() {
    let product =
        mgex_sp3(AnalysisCenter::Esa, date(2024, 6, 24), None).expect("ESA final SP3 product");
    let identity = product.identity().expect("identity");

    assert_eq!(identity.family, ProductType::Sp3);
    assert_eq!(identity.publisher, ProductPublisher::Esa);
    assert_eq!(identity.solution, SolutionClass::Final);
    assert_eq!(identity.campaign, ProductCampaign::MultiGnss);
    assert_eq!(identity.format, ProductFormat::Sp3);
    assert_eq!(identity.version, 0);
    assert_eq!(identity.span, "01D");
    assert_eq!(identity.sample, "05M");
    assert_eq!(
        identity.official_filename,
        "ESA0MGNFIN_20241760000_01D_05M_ORB.SP3"
    );

    let direct = product
        .distribution_location(DistributionSource::Direct)
        .expect("direct location");
    let in_memory = product
        .distribution_location(DistributionSource::InMemory)
        .expect("in-memory location");
    assert_eq!(product.identity().expect("identity"), identity);
    assert_eq!(direct.source, DistributionSource::Direct);
    assert_eq!(in_memory.source, DistributionSource::InMemory);
    assert_eq!(direct.compression, ArchiveCompression::Gzip);
    assert_eq!(in_memory.compression, ArchiveCompression::None);
    assert_eq!(in_memory.original_url, None);
}

#[test]
fn cddis_does_not_substitute_for_esa_mgex_final_sp3() {
    let product =
        mgex_sp3(AnalysisCenter::Esa, date(2024, 6, 24), None).expect("ESA final SP3 product");
    let identity = product.identity().expect("identity");
    let expected = DataCatalogError::UnsupportedDistributionEra {
        source: DistributionSource::NasaCddis,
        center: AnalysisCenter::Esa,
        product_type: ProductType::Sp3,
        date: date(2024, 6, 24),
    };
    assert_eq!(cddis_archive_url(&identity), Err(expected.clone()));
    assert_eq!(
        product.distribution_location(DistributionSource::NasaCddis),
        Err(expected)
    );
}

#[test]
fn cddis_rejects_unmodeled_pretransition_long_ionex_names() {
    let pretransition = ProductDate::from_gps_week_day(2237, 6).expect("week 2237");
    let identity = mgex_ionex(AnalysisCenter::Esa, pretransition, None)
        .expect("ESA direct IONEX")
        .identity()
        .expect("ESA IONEX identity");
    let expected = DataCatalogError::UnsupportedDistributionEra {
        source: DistributionSource::NasaCddis,
        center: AnalysisCenter::Esa,
        product_type: ProductType::Ionex,
        date: pretransition,
    };
    assert_eq!(cddis_archive_url(&identity), Err(expected.clone()));
    assert_eq!(
        distribution_location_for_identity(&identity, DistributionSource::NasaCddis),
        Err(expected)
    );
}

#[test]
fn cddis_ionex_path_uses_current_year_and_day_of_year_layout() {
    let product = rapid_ionex(date(2026, 6, 13), None).expect("CODE rapid IONEX");
    let identity = product.identity().expect("identity");
    assert_eq!(identity.publisher, ProductPublisher::Code);
    assert_eq!(identity.solution, SolutionClass::Rapid);
    assert_eq!(identity.campaign, ProductCampaign::Operational);
    assert_eq!(identity.format, ProductFormat::Ionex);
    assert_eq!(
        cddis_archive_url(&identity).expect("CDDIS URL"),
        "https://cddis.nasa.gov/archive/gnss/products/ionex/2026/164/\
COD0OPSRAP_20261640000_01D_01H_GIM.INX.gz"
    );
}

#[test]
fn exact_request_and_cache_key_keep_source_selection_explicit() {
    let product = ops_ultra_sp3(AnalysisCenter::IgsUlt, date(2024, 9, 3), None, Some("0600"))
        .expect("IGS ultra product");
    let identity = product.identity().expect("identity");
    let request = ProductRequest::new(
        identity.clone(),
        vec![DistributionSource::NasaCddis, DistributionSource::Direct],
    )
    .expect("request");
    assert_eq!(request.identity, identity);
    assert_eq!(
        request.distributors,
        vec![DistributionSource::NasaCddis, DistributionSource::Direct]
    );
    assert_ne!(
        request
            .identity
            .cache_relpath(DistributionSource::NasaCddis)
            .expect("CDDIS cache path"),
        request
            .identity
            .cache_relpath(DistributionSource::Direct)
            .expect("direct cache path")
    );
    assert_eq!(
        ProductRequest::new(identity, vec![]),
        Err(DataCatalogError::NoDistributionSources)
    );
}

#[test]
fn exact_identity_key_is_stable_across_interfaces() {
    let identity = mgex_sp3(AnalysisCenter::Cod, date(2026, 7, 12), None)
        .expect("CODE product")
        .identity()
        .expect("identity");
    assert_eq!(identity.analysis_center, AnalysisCenter::Cod);
    assert_eq!(identity.format_version, None);
    assert_eq!(
        identity.key().expect("cache key"),
        "cod-final-a91258c21fa4860c34ce"
    );
}

#[test]
fn exact_product_set_requires_every_declared_identity_before_processing() {
    let first = mgex_sp3(AnalysisCenter::Cod, date(2026, 7, 12), None)
        .expect("first product")
        .identity()
        .expect("first identity");
    let second = mgex_sp3(AnalysisCenter::Cod, date(2026, 7, 13), None)
        .expect("second product")
        .identity()
        .expect("second identity");

    assert_eq!(
        validate_exact_product_set(
            &[first.clone(), second.clone()],
            &[second.clone(), first.clone()]
        ),
        Ok(())
    );
    assert_eq!(
        validate_exact_product_set(&[], &[]),
        Err(ExactProductSetError::EmptyExpected)
    );
    assert_eq!(
        validate_exact_product_set(
            &[first.clone(), second.clone()],
            std::slice::from_ref(&first),
        ),
        Err(ExactProductSetError::Mismatch {
            missing: vec![second],
            unexpected: vec![],
            duplicate_expected: vec![],
            duplicate_available: vec![],
        })
    );
}

#[test]
fn exact_product_set_rejects_duplicates_and_undeclared_products() {
    let first = mgex_sp3(AnalysisCenter::Cod, date(2026, 7, 12), None)
        .expect("first product")
        .identity()
        .expect("first identity");
    let second = mgex_sp3(AnalysisCenter::Cod, date(2026, 7, 13), None)
        .expect("second product")
        .identity()
        .expect("second identity");

    assert_eq!(
        validate_exact_product_set(
            &[first.clone(), first.clone()],
            &[first.clone(), second.clone(), second.clone()]
        ),
        Err(ExactProductSetError::Mismatch {
            missing: vec![],
            unexpected: vec![second.clone()],
            duplicate_expected: vec![first],
            duplicate_available: vec![second],
        })
    );
}

#[test]
fn exact_product_set_distinguishes_the_predicted_lines_for_one_map_date() {
    let predicted_one_day = predicted_ionex(AnalysisCenter::CodPrd1, date(2026, 7, 15), None)
        .expect("one-day prediction")
        .identity()
        .expect("one-day identity");
    let predicted_two_day = predicted_ionex(AnalysisCenter::CodPrd2, date(2026, 7, 14), None)
        .expect("two-day prediction")
        .identity()
        .expect("two-day identity");
    assert_eq!(predicted_one_day.date, predicted_two_day.date);
    assert_eq!(
        predicted_one_day.official_filename,
        "COD0OPSP0D_20261960000_01D_01H_GIM.INX"
    );
    assert_eq!(
        predicted_two_day.official_filename,
        "COD0OPSP1D_20261960000_01D_01H_GIM.INX"
    );

    assert_eq!(
        validate_exact_product_set(
            std::slice::from_ref(&predicted_one_day),
            std::slice::from_ref(&predicted_two_day),
        ),
        Err(ExactProductSetError::Mismatch {
            missing: vec![predicted_one_day],
            unexpected: vec![predicted_two_day],
            duplicate_expected: vec![],
            duplicate_available: vec![],
        })
    );
}

#[test]
fn caller_constructed_identity_must_agree_with_its_official_filename() {
    let product = mgex_sp3(AnalysisCenter::Cod, date(2026, 7, 12), None).expect("CODE SP3");
    let identity = product.identity().expect("identity");
    assert_eq!(identity.campaign, ProductCampaign::MultiGnssExperiment);
    assert_eq!(identity.validate(), Ok(()));

    let mut inconsistent = identity.clone();
    inconsistent.publisher = ProductPublisher::Esa;
    assert_eq!(
        inconsistent.validate(),
        Err(DataCatalogError::InconsistentProductIdentity {
            field: "official_filename",
        })
    );
    assert_eq!(
        cddis_archive_url(&inconsistent),
        Err(DataCatalogError::InconsistentProductIdentity {
            field: "official_filename",
        })
    );
    assert_eq!(
        ProductRequest::new(inconsistent.clone(), vec![DistributionSource::NasaCddis]),
        Err(DataCatalogError::InconsistentProductIdentity {
            field: "official_filename",
        })
    );
    assert_eq!(
        inconsistent.cache_relpath(DistributionSource::NasaCddis),
        Err(DataCatalogError::InconsistentProductIdentity {
            field: "official_filename",
        })
    );

    let mut unsafe_identity = identity;
    unsafe_identity.official_filename = "../escape.SP3".to_string();
    assert_eq!(
        unsafe_identity.cache_relpath(DistributionSource::NasaCddis),
        Err(DataCatalogError::InvalidOfficialFilename(
            "../escape.SP3".to_string()
        ))
    );
}

#[test]
fn caller_constructed_unsupported_center_product_is_rejected_before_location() {
    let rapid_ionex = rapid_ionex(date(2026, 6, 13), None)
        .expect("rapid IONEX")
        .identity()
        .expect("identity");
    let mut unsupported = rapid_ionex;
    unsupported.family = ProductType::Sp3;
    unsupported.format = ProductFormat::Sp3;
    unsupported.sample = "05M".to_string();
    unsupported.official_filename = "COD0OPSRAP_20261640000_01D_05M_ORB.SP3".to_string();

    let expected = DataCatalogError::UnsupportedProduct {
        center: AnalysisCenter::CodRap,
        product_type: ProductType::Sp3,
    };
    assert_eq!(unsupported.validate(), Err(expected.clone()));
    assert_eq!(
        sidereon_core::data::distribution_location_for_identity(
            &unsupported,
            DistributionSource::Direct,
        ),
        Err(expected)
    );
}

#[test]
fn broadcast_navigation_identity_validates_fields_not_encoded_in_filename() {
    let product = mgex_nav(AnalysisCenter::Igs, date(2026, 7, 12), None).expect("IGS NAV");
    let identity = product.identity().expect("identity");
    assert_eq!(identity.validate(), Ok(()));

    let mut inconsistent = identity;
    inconsistent.sample = "30S".to_string();
    assert_eq!(
        inconsistent.validate(),
        Err(DataCatalogError::UnsupportedSample {
            center: AnalysisCenter::Igs,
            product_type: ProductType::Nav,
            sample: "30S".to_string(),
        })
    );
}

#[test]
fn local_sources_have_no_network_url_and_cddis_does_not_expand_family_scope() {
    let sp3 = mgex_sp3(AnalysisCenter::Cod, date(2026, 4, 30), None).expect("SP3");
    let local = sp3
        .distribution_location(DistributionSource::LocalFile)
        .expect("local location");
    assert_eq!(local.original_url, None);
    assert_eq!(local.compression, ArchiveCompression::None);

    let nav = mgex_nav(AnalysisCenter::Igs, date(2020, 6, 25), None).expect("NAV");
    assert_eq!(
        nav.distribution_location(DistributionSource::NasaCddis),
        Err(DataCatalogError::UnsupportedDistribution {
            source: DistributionSource::NasaCddis,
            product_type: ProductType::Nav,
        })
    );
}

#[test]
fn clock_and_broadcast_nav_urls_match_binding_catalog_examples() {
    let clk = mgex_clk(AnalysisCenter::Gfz, date(2020, 6, 24), None).expect("GFZ clock product");
    assert_eq!(
        clk.canonical_filename().expect("filename"),
        "GFZ0OPSRAP_20201760000_01D_30S_CLK.CLK"
    );
    assert_eq!(
        clk.archive_url().expect("url"),
        "https://isdc-data.gfz.de/gnss/products/rapid/w2111/GFZ0OPSRAP_20201760000_01D_30S_CLK.CLK.gz"
    );

    let nav =
        mgex_nav(AnalysisCenter::Igs, date(2020, 6, 25), None).expect("IGS broadcast nav product");
    assert_eq!(
        nav.canonical_filename().expect("filename"),
        "BRDC00WRD_R_20201770000_01D_MN.rnx"
    );
    assert_eq!(
        nav.archive_url().expect("url"),
        "https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2020/177/BRDC00WRD_R_20201770000_01D_MN.rnx.gz"
    );
}

#[test]
fn station_observation_derivation_matches_binding_catalog_examples() {
    assert_eq!(
        station_obs_filename("ESBC00DNK", date(2020, 6, 25), "30S").expect("filename"),
        "ESBC00DNK_R_20201770000_01D_30S_MO.crx"
    );
    assert_eq!(
        station_obs_url("WTZR00DEU", date(2020, 6, 25), "30S").expect("url"),
        "https://igs.bkg.bund.de/root_ftp/IGS/obs/2020/177/WTZR00DEU_R_20201770000_01D_30S_MO.crx.gz"
    );
    assert_eq!(station_obs_protocol(), ArchiveProtocol::Https);

    let obs = station_obs("WTZR00DEU", date(2020, 6, 25), None).expect("station obs product");
    assert_eq!(
        obs.canonical_filename().expect("filename"),
        "WTZR00DEU_R_20201770000_01D_30S_MO.crx"
    );
    assert_eq!(
        obs.archive_url().expect("url"),
        "https://igs.bkg.bund.de/root_ftp/IGS/obs/2020/177/WTZR00DEU_R_20201770000_01D_30S_MO.crx.gz"
    );
}

#[test]
fn mirror_gating_matches_binding_catalog() {
    let err = product_convention(AnalysisCenter::Igs, ProductType::Ionex)
        .expect_err("IGS IONEX is mirror gated");
    assert_eq!(
        err,
        DataCatalogError::NoOpenMirror {
            center: "igs".to_string(),
            product_type: "ionex".to_string()
        }
    );

    assert!(no_open_mirrors()
        .iter()
        .any(|entry| entry.center == "grg" && entry.product_type == "sp3"));
    assert_eq!(
        open_mirror_code("grg_ult", "clk"),
        Err(DataCatalogError::NoOpenMirror {
            center: "grg_ult".to_string(),
            product_type: "clk".to_string()
        })
    );
    assert!(open_mirror_code("igs", "nav").is_ok());
}

#[test]
fn predicted_ionex_aliases_apply_the_existing_date_offset() {
    let prd1 = predicted_ionex(AnalysisCenter::CodPrd1, date(2026, 6, 14), None).expect("prd1");
    assert_eq!(
        prd1.canonical_filename().expect("filename"),
        "COD0OPSP0D_20261650000_01D_01H_GIM.INX"
    );

    let prd2 = predicted_ionex(AnalysisCenter::CodPrd2, date(2026, 6, 14), None).expect("prd2");
    assert_eq!(
        prd2.canonical_filename().expect("filename"),
        "COD0OPSP1D_20261660000_01D_01H_GIM.INX"
    );

    let same_map_prd1 =
        predicted_ionex(AnalysisCenter::CodPrd1, date(2026, 6, 15), None).expect("prd1");
    assert_eq!(same_map_prd1.date, prd2.date);
    assert_eq!(
        same_map_prd1.canonical_filename().expect("filename"),
        "COD0OPSP0D_20261660000_01D_01H_GIM.INX"
    );
    assert_ne!(
        same_map_prd1.identity().expect("identity").key(),
        prd2.identity().expect("identity").key(),
        "prediction horizon must remain part of the normalized cache identity"
    );
    assert_ne!(
        same_map_prd1
            .identity()
            .expect("one-day identity")
            .cache_relpath(DistributionSource::Direct)
            .expect("one-day cache path"),
        prd2.identity()
            .expect("two-day identity")
            .cache_relpath(DistributionSource::Direct)
            .expect("two-day cache path"),
        "the two predicted lines must not collide for one map date"
    );
}

/// CODE archives both predicted lines under `CODE/IONO/PRD/`, one filename
/// token per prediction lead, with no year directory (recorded in
/// `fixtures/listings/aiub-iono-prd-20260923.csv`).
#[test]
fn predicted_ionex_direct_urls_use_the_aiub_prd_archive() {
    let one_day = predicted_ionex(AnalysisCenter::CodPrd1, date(2026, 7, 15), None)
        .expect("one-day predicted IONEX");
    assert_eq!(
        one_day.archive_url().expect("one-day direct URL"),
        "https://www.aiub.unibe.ch/download/CODE/IONO/PRD/\
COD0OPSP0D_20261960000_01D_01H_GIM.INX.gz"
    );

    let two_day = predicted_ionex(AnalysisCenter::CodPrd2, date(2026, 7, 15), None)
        .expect("two-day predicted IONEX");
    assert_eq!(
        two_day.archive_url().expect("two-day direct URL"),
        "https://www.aiub.unibe.ch/download/CODE/IONO/PRD/\
COD0OPSP1D_20261970000_01D_01H_GIM.INX.gz"
    );

    let boundary = predicted_ionex(AnalysisCenter::CodPrd2, date(2026, 12, 31), None)
        .expect("year-boundary two-day predicted IONEX");
    assert_eq!(boundary.date, date(2027, 1, 1));
    assert_eq!(
        boundary.archive_url().expect("year-boundary two-day URL"),
        "https://www.aiub.unibe.ch/download/CODE/IONO/PRD/\
COD0OPSP1D_20270010000_01D_01H_GIM.INX.gz"
    );
}

/// Cross-line predicted-IONEX walk: both candidates cover the SAME map date
/// (2026 day 217), carry their own line's filename token, and keep the
/// distinct line identities that name which artifact was actually served.
#[test]
fn predicted_ionex_line_candidates_share_map_date_and_name_their_line() {
    let map_date = date(2026, 8, 5); // 2026 day-of-year 217
    let candidates =
        predicted_ionex_line_candidates(map_date, None).expect("cross-line candidates");
    assert_eq!(candidates.len(), 2);

    let one_day = &candidates[0];
    let two_day = &candidates[1];
    assert_eq!(one_day.center, AnalysisCenter::CodPrd1);
    assert_eq!(two_day.center, AnalysisCenter::CodPrd2);
    assert_eq!(one_day.date, map_date);
    assert_eq!(two_day.date, map_date);

    // Same map date and archive directory, one filename token per line.
    assert_eq!(
        one_day.canonical_filename().expect("one-day filename"),
        "COD0OPSP0D_20262170000_01D_01H_GIM.INX"
    );
    assert_eq!(
        two_day.canonical_filename().expect("two-day filename"),
        "COD0OPSP1D_20262170000_01D_01H_GIM.INX"
    );
    assert_eq!(
        one_day.archive_url().expect("one-day URL"),
        "https://www.aiub.unibe.ch/download/CODE/IONO/PRD/\
COD0OPSP0D_20262170000_01D_01H_GIM.INX.gz"
    );
    assert_eq!(
        two_day.archive_url().expect("two-day URL"),
        "https://www.aiub.unibe.ch/download/CODE/IONO/PRD/\
COD0OPSP1D_20262170000_01D_01H_GIM.INX.gz"
    );

    let one_day_identity = one_day.identity().expect("P1 identity");
    let two_day_identity = two_day.identity().expect("P2 identity");
    // The same-map-date invariant holds at the identity level too - the
    // level that provenance records and cache paths are keyed by.
    assert_eq!(one_day_identity.date, map_date);
    assert_eq!(two_day_identity.date, map_date);
    assert_eq!(one_day_identity.prediction_horizon_days, Some(1));
    assert_eq!(two_day_identity.prediction_horizon_days, Some(2));
    assert_ne!(
        one_day_identity.key().expect("P1 key"),
        two_day_identity.key().expect("P2 key"),
        "the resolved line must remain distinguishable in provenance"
    );
    assert_ne!(
        one_day_identity
            .cache_relpath(DistributionSource::Direct)
            .expect("P1 cache path"),
        two_day_identity
            .cache_relpath(DistributionSource::Direct)
            .expect("P2 cache path"),
        "a cached P2 artifact must never resolve under the P1 identity"
    );

    // The walk agrees exactly with the single-line request API.
    assert_eq!(
        two_day,
        &predicted_ionex(AnalysisCenter::CodPrd2, date(2026, 8, 4), None)
            .expect("single-line P2 request")
    );
}

/// Wuhan MGEX near-real-time orbit line: every derived value below was
/// verified against the live archive on 2026-08-04
/// (`ftp://igs.gnsswhu.cn/pub/gps/products/mgex/2430/`, recorded in
/// `fixtures/listings/whu-mgex-2430-20260804.txt`).
#[test]
fn wum_nrt_catalog_derivation_matches_live_archive() {
    let spec = ops_ultra_sp3(AnalysisCenter::WumNrt, date(2026, 8, 3), None, Some("0500"))
        .expect("WUM NRT product");
    assert_eq!(
        spec.canonical_filename().expect("filename"),
        "WUM0MGXNRT_20262150500_02D_05M_ORB.SP3"
    );
    assert_eq!(
        spec.archive_url().expect("URL"),
        "ftp://igs.gnsswhu.cn/pub/gps/products/mgex/2430/\
WUM0MGXNRT_20262150500_02D_05M_ORB.SP3.gz"
    );

    let identity = spec.identity().expect("identity");
    assert_eq!(identity.publisher, ProductPublisher::Whu);
    assert_eq!(identity.solution, SolutionClass::NearRealTime);
    assert_eq!(identity.solution.code(), "near_real_time");
    assert_eq!(identity.campaign, ProductCampaign::MultiGnssExperiment);
    assert_eq!(identity.span, "02D");
    assert_eq!(identity.sample, "05M");

    let entry = catalog()
        .iter()
        .find(|entry| entry.center == AnalysisCenter::WumNrt)
        .expect("catalog entry");
    assert_eq!(entry.protocol, ArchiveProtocol::Ftp);
    assert_eq!(entry.issues.len(), 24, "hourly issue rhythm");

    assert_eq!(
        sp3_content_start_convention(AnalysisCenter::WumNrt, date(2026, 8, 3), Some("0500")),
        Ok(Sp3ContentStartConvention::FilenameEpoch)
    );
}

/// The WUM NRT era gate refuses dates before the archive-verified first NRT
/// day (2024-07-03); the discontinued hourly `WUM0MGXULA` era and the
/// publication gap that followed it must not be assigned NRT filenames.
#[test]
fn wum_nrt_refuses_pre_nrt_archive_eras() {
    assert_eq!(
        ops_ultra_sp3(AnalysisCenter::WumNrt, date(2024, 7, 2), None, Some("0000")),
        Err(DataCatalogError::UnsupportedProductEra {
            center: AnalysisCenter::WumNrt,
            product_type: ProductType::Sp3,
            date: date(2024, 7, 2),
        })
    );
    assert!(ops_ultra_sp3(AnalysisCenter::WumNrt, date(2024, 7, 3), None, Some("0300")).is_ok());

    // Sub-hourly issues are not published.
    assert_eq!(
        ops_ultra_sp3(AnalysisCenter::WumNrt, date(2026, 8, 3), None, Some("0530")),
        Err(DataCatalogError::UnsupportedIssue {
            center: AnalysisCenter::WumNrt,
            issue: "0530".to_string(),
        })
    );
}

/// The hourly rhythm feeds the shared ultra-issue walk: at 05:30 the newest
/// candidate is the 0500 issue and every hour of the previous day is still
/// enumerated, newest first.
#[test]
fn wum_nrt_issue_candidates_walk_hourly_newest_first() {
    let target = ProductDateTime::new(date(2026, 8, 3), 5, 30, 0).expect("target");
    let candidates =
        ultra_issue_candidates(AnalysisCenter::WumNrt, target).expect("issue candidates");
    assert_eq!(
        candidates[0],
        UltraIssue::new(date(2026, 8, 3), "0500").expect("issue")
    );
    assert_eq!(
        candidates[1],
        UltraIssue::new(date(2026, 8, 3), "0400").expect("issue")
    );
    // Six issues today (0000-0500) plus all 24 of the previous day.
    assert_eq!(candidates.len(), 30);
    assert_eq!(
        candidates.last(),
        Some(&UltraIssue::new(date(2026, 8, 2), "0000").expect("issue"))
    );
}

/// No exact CDDIS mapping is cataloged for the WHU near-real-time line, so it
/// is not projected onto CDDIS (the ESA final-line rule).
#[test]
fn wum_nrt_is_not_projected_onto_cddis() {
    let identity = ops_ultra_sp3(AnalysisCenter::WumNrt, date(2026, 8, 3), None, Some("0500"))
        .expect("WUM NRT product")
        .identity()
        .expect("identity");
    assert_eq!(
        distribution_location_for_identity(&identity, DistributionSource::NasaCddis),
        Err(DataCatalogError::UnsupportedDistributionEra {
            source: DistributionSource::NasaCddis,
            center: AnalysisCenter::WumNrt,
            product_type: ProductType::Sp3,
            date: date(2026, 8, 3),
        })
    );
}

fn listing_fixture(name: &str) -> String {
    let path = format!(
        "{}/tests/fixtures/listings/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path}: {error}"))
}

/// Acceptance scenario, recorded 2026-08-04: the GFZ ultra archive listing
/// answers "what is the newest published issue" and "how far behind nominal"
/// without fetching any product bytes. The newest orbit in the recorded
/// listing is the day-215 03:00 issue, published (archive-local mtime text
/// `2026-08-04 08:20`) roughly 28 hours after its nominal issue time.
#[test]
fn publication_status_reports_gfz_ultra_lag_from_recorded_listing() {
    let objects = parse_archive_listing(&listing_fixture("gfz-ultra-w2430-20260804.html"))
        .expect("recognized listing");
    let newest = newest_published_product(AnalysisCenter::GfzUlt, ProductType::Sp3, &objects)
        .expect("supported line")
        .expect("published objects exist");
    assert_eq!(
        newest,
        PublishedProduct {
            date: date(2026, 8, 3),
            issue: "0300".to_string(),
            filename: "GFZ0OPSULT_20262150300_02D_05M_ORB.SP3".to_string(),
            observed_at: Some("2026-08-04 08:20".to_string()),
        }
    );

    let now = ProductDateTime::new(date(2026, 8, 4), 7, 8, 0).expect("query time");
    assert_eq!(
        published_issue_age_minutes(&newest, now).expect("age"),
        28 * 60 + 8,
        "the newest issue ran about 28 hours behind its nominal epoch"
    );
}

/// The ESA XHTML-table autoindex flavor parses to the same shape: newest
/// recorded ESA ultra is the day-215 00:00 issue.
#[test]
fn publication_status_parses_the_esa_table_autoindex() {
    let objects = parse_archive_listing(&listing_fixture("esa-2430-20260804.html"))
        .expect("recognized listing");
    let newest = newest_published_product(AnalysisCenter::EsaUlt, ProductType::Sp3, &objects)
        .expect("supported line")
        .expect("published objects exist");
    assert_eq!(
        newest,
        PublishedProduct {
            date: date(2026, 8, 3),
            issue: "0000".to_string(),
            filename: "ESA0OPSULT_20262150000_02D_05M_ORB.SP3".to_string(),
            observed_at: Some("2026-08-04 01:45".to_string()),
        }
    );
}

/// The IGS combined ultra at BKG, recorded 2026-08-04: the current week's
/// directory did not exist yet (its 404 body is an error page, not a
/// listing, and the closed dialect detection refuses it), and the bounded
/// week walk-back finds the newest published issue in the previous week's
/// directory - day 209 18:00, published `2026-07-29 21:00`.
#[test]
fn publication_status_walks_back_one_week_for_the_recorded_bkg_state() {
    let urls = publication_listing_urls(AnalysisCenter::IgsUlt, ProductType::Sp3, date(2026, 8, 4))
        .expect("listing URLs");
    assert_eq!(
        urls,
        vec![
            "https://igs.bkg.bund.de/root_ftp/IGS/products/2430/".to_string(),
            "https://igs.bkg.bund.de/root_ftp/IGS/products/2429/".to_string(),
        ]
    );

    // The recorded 404 body reaches the parser only if a transport layer
    // mistakes an error page for a listing; the closed dialect detection
    // refuses it rather than reporting an empty week.
    assert!(matches!(
        parse_archive_listing(&listing_fixture("bkg-igs-2430-404-20260804.html")),
        Err(DataCatalogError::UnrecognizedArchiveListing { .. })
    ));

    let previous_week = parse_archive_listing(&listing_fixture("bkg-igs-2429-20260804.html"))
        .expect("recognized listing");
    let newest = newest_published_product(AnalysisCenter::IgsUlt, ProductType::Sp3, &previous_week)
        .expect("supported line")
        .expect("published objects exist");
    assert_eq!(
        newest,
        PublishedProduct {
            date: date(2026, 7, 28),
            issue: "1800".to_string(),
            filename: "IGS0OPSULT_20262091800_02D_15M_ORB.SP3".to_string(),
            observed_at: Some("2026-07-29 21:00".to_string()),
        }
    );
}

/// A space is legal CSV path content (`;` delimits fields): AIUB's live
/// whole-tree listing carries unrelated objects with spaces in their names
/// (the recorded fixture ends with a verbatim conference-PDF row), and one
/// such row must not reject the listing - it is an ordinary object that
/// never matches a product filename.
#[test]
fn aiub_csv_rows_with_spaces_are_objects_not_grammar_violations() {
    let objects = parse_archive_listing(&listing_fixture("aiub-iono-prd-20260923.csv"))
        .expect("recognized listing");
    assert!(objects
        .iter()
        .any(|object| object.path.contains(' ') && object.path.ends_with(".pdf")));

    // The space-path object changes nothing for product selection.
    let newest = newest_published_product(AnalysisCenter::CodPrd2, ProductType::Ionex, &objects)
        .expect("supported line")
        .expect("published objects exist");
    assert_eq!(newest.date, date(2026, 9, 23));
}

/// Dialect detection is closed: a body that fits no recognized listing
/// grammar is a typed error, never a best-effort empty result. A silent
/// empty parse would read as "nothing published" - exactly the wrong answer
/// for an error page, a login interstitial, or an archive format change.
#[test]
fn parse_archive_listing_refuses_unrecognized_bodies() {
    for (body, what) in [
        ("", "empty body"),
        ("   \n\t\n", "whitespace-only body"),
        (
            "This mirror has moved.\nPlease update your bookmarks.",
            "prose",
        ),
        (
            "<html><body><h1>503 Service Unavailable</h1></body></html>",
            "error page without an autoindex marker",
        ),
        (
            "{\"objects\": [\"GFZ0OPSULT_20262150000_02D_05M_ORB.SP3.gz\"]}",
            "a JSON body",
        ),
    ] {
        assert!(
            matches!(
                parse_archive_listing(body),
                Err(DataCatalogError::UnrecognizedArchiveListing { .. })
            ),
            "{what} must be refused"
        );
    }

    // A row violating its recognized dialect's grammar is also refused:
    // truncation or corruption must not shrink to a shorter listing.
    let truncated_csv =
        "CODE/IONO/PRD/COD0OPSP0D_20262650000_01D_01H_GIM.INX.gz;1;2026-09-22T10:00:02Z;00\n\
CODE/IONO/PRD/COD0OPSP1D_2026";
    assert!(matches!(
        parse_archive_listing(truncated_csv),
        Err(DataCatalogError::UnrecognizedArchiveListing { .. })
    ));
    let corrupted_ftp =
        "-r--r--r--    1 0 0 100 Aug 04 06:30 WUM0MGXNRT_20262150500_02D_05M_ORB.SP3.gz\n\
<<< transfer aborted >>>";
    assert!(matches!(
        parse_archive_listing(corrupted_ftp),
        Err(DataCatalogError::UnrecognizedArchiveListing { .. })
    ));
}

/// The WHU FTP listing flavor: newest recorded NRT orbit is the day-215
/// 05:00 issue.
#[test]
fn publication_status_parses_the_whu_ftp_listing() {
    let objects = parse_archive_listing(&listing_fixture("whu-mgex-2430-20260804.txt"))
        .expect("recognized listing");
    let newest = newest_published_product(AnalysisCenter::WumNrt, ProductType::Sp3, &objects)
        .expect("supported line")
        .expect("published objects exist");
    assert_eq!(
        newest,
        PublishedProduct {
            date: date(2026, 8, 3),
            issue: "0500".to_string(),
            filename: "WUM0MGXNRT_20262150500_02D_05M_ORB.SP3".to_string(),
            observed_at: Some("Aug 04 06:30".to_string()),
        }
    );
}

/// The AIUB whole-tree CSV attributes objects to the correct predicted line
/// by filename token within `CODE/IONO/PRD/`: in the state recorded on
/// 2026-09-23 the one-day line's newest map is day 265 while the two-day
/// line's is day 266. The rolling copies CODE keeps at the tree root and the
/// four-day `COD0OPSP4D` maps in the same directory belong to neither line.
#[test]
fn publication_status_separates_the_aiub_predicted_lines() {
    let objects = parse_archive_listing(&listing_fixture("aiub-iono-prd-20260923.csv"))
        .expect("recognized listing");

    let one_day = newest_published_product(AnalysisCenter::CodPrd1, ProductType::Ionex, &objects)
        .expect("supported line")
        .expect("published objects exist");
    assert_eq!(one_day.date, date(2026, 9, 22));
    assert_eq!(one_day.filename, "COD0OPSP0D_20262650000_01D_01H_GIM.INX");
    assert_eq!(one_day.observed_at.as_deref(), Some("2026-09-22T10:00:02Z"));

    let two_day = newest_published_product(AnalysisCenter::CodPrd2, ProductType::Ionex, &objects)
        .expect("supported line")
        .expect("published objects exist");
    assert_eq!(two_day.date, date(2026, 9, 23));
    assert_eq!(two_day.filename, "COD0OPSP1D_20262660000_01D_01H_GIM.INX");
    assert_eq!(two_day.observed_at.as_deref(), Some("2026-09-22T10:00:02Z"));

    let root_copies_only: Vec<_> = objects
        .iter()
        .filter(|object| !object.path.starts_with("CODE/IONO/"))
        .cloned()
        .collect();
    assert!(root_copies_only
        .iter()
        .any(|object| object.path == "CODE/COD0OPSP1D_20262660000_01D_01H_GIM.INX.gz"));
    for center in [AnalysisCenter::CodPrd1, AnalysisCenter::CodPrd2] {
        assert_eq!(
            newest_published_product(center, ProductType::Ionex, &root_copies_only)
                .expect("supported line"),
            None,
            "a rolling root copy is not the archived object"
        );
    }

    assert_eq!(
        publication_listing_urls(
            AnalysisCenter::CodPrd1,
            ProductType::Ionex,
            date(2026, 8, 4)
        )
        .expect("listing URLs"),
        vec!["https://www.aiub.unibe.ch/download/full_listing.csv".to_string()]
    );
}

/// Acceptance scenario, recorded 2026-09-23: a predicted-IONEX request for
/// map date 266, whose one-day object was not yet published while the
/// two-day object existed, resolves through the cross-line walk to the
/// two-day artifact, and the resolved identity names the two-day line. For
/// map date 265 both lines were published and the walk keeps its one-day
/// preference.
#[test]
fn cross_line_walk_resolves_the_recorded_one_day_gap_to_two_day() {
    let objects = parse_archive_listing(&listing_fixture("aiub-iono-prd-20260923.csv"))
        .expect("recognized listing");

    let gap_candidates =
        predicted_ionex_line_candidates(date(2026, 9, 23), None).expect("candidates");
    let resolved = resolve_first_published(&gap_candidates, &objects)
        .expect("resolvable")
        .expect("one line is published");
    assert_eq!(resolved, 1, "one-day unpublished, two-day published");
    let identity = gap_candidates[resolved].identity().expect("identity");
    assert_eq!(identity.analysis_center, AnalysisCenter::CodPrd2);
    assert_eq!(identity.prediction_horizon_days, Some(2));
    assert_eq!(
        identity.date,
        date(2026, 9, 23),
        "the map date is never substituted"
    );

    let full_candidates =
        predicted_ionex_line_candidates(date(2026, 9, 22), None).expect("candidates");
    assert_eq!(
        resolve_first_published(&full_candidates, &objects).expect("resolvable"),
        Some(0),
        "when the one-day map is published the walk prefers it"
    );
}

/// The walk stays whole across a civil year boundary: the two-day line for a
/// January 1 map date is produced on December 31 but keeps the map date's
/// identity year.
#[test]
fn predicted_ionex_line_candidates_cross_the_year_boundary() {
    let map_date = date(2027, 1, 1);
    let candidates =
        predicted_ionex_line_candidates(map_date, None).expect("year-boundary candidates");
    assert_eq!(candidates.len(), 2);
    assert!(candidates.iter().all(|spec| spec.date == map_date));
    assert_eq!(
        candidates[1].archive_url().expect("two-day URL"),
        "https://www.aiub.unibe.ch/download/CODE/IONO/PRD/\
COD0OPSP1D_20270010000_01D_01H_GIM.INX.gz"
    );
}

#[test]
fn ultra_rapid_sp3_urls_match_binding_catalog_examples() {
    let igs = ops_ultra_sp3(AnalysisCenter::IgsUlt, date(2024, 9, 3), None, Some("0600"))
        .expect("IGS ultra SP3 product");
    assert_eq!(
        igs.canonical_filename().expect("filename"),
        "IGS0OPSULT_20242470600_02D_15M_ORB.SP3"
    );
    assert_eq!(
        igs.archive_url().expect("url"),
        "https://igs.bkg.bund.de/root_ftp/IGS/products/2330/IGS0OPSULT_20242470600_02D_15M_ORB.SP3.gz"
    );

    let esa = ops_ultra_sp3(AnalysisCenter::EsaUlt, date(2024, 9, 3), None, Some("0600"))
        .expect("ESA ultra SP3 product");
    assert_eq!(
        esa.archive_url().expect("url"),
        "https://navigation-office.esa.int/products/gnss-products/2330/ESA0OPSULT_20242470600_02D_15M_ORB.SP3.gz"
    );

    let cod = ops_ultra_sp3(AnalysisCenter::CodUlt, date(2026, 7, 14), None, None)
        .expect("CODE ultra SP3 product");
    assert_eq!(
        cod.canonical_filename().expect("filename"),
        "COD0OPSULT_20261950000_01D_05M_ORB.SP3"
    );
    assert_eq!(
        cod.archive_url().expect("url"),
        "https://www.aiub.unibe.ch/download/CODE/COD0OPSULT_20261950000_01D_05M_ORB.SP3"
    );
}

#[test]
fn ultra_rapid_sp3_locations_include_only_evidenced_dated_products() {
    let esa = ultra_sp3_locations(AnalysisCenter::EsaUlt, date(2026, 7, 12), "1800")
        .expect("ESA candidates");
    assert_eq!(esa.len(), 1);
    assert_eq!(esa[0].pattern, "primary_02D_05M");
    assert!(esa[0].filename.ends_with("_02D_05M_ORB.SP3"));

    let igs = ultra_sp3_locations(AnalysisCenter::IgsUlt, date(2026, 7, 12), "1800")
        .expect("IGS candidates");
    assert_eq!(igs.len(), 1);
    assert_eq!(igs[0].pattern, "primary_02D_15M");

    let code = ultra_sp3_locations(AnalysisCenter::CodUlt, date(2026, 7, 14), "0000")
        .expect("CODE candidates");
    assert_eq!(code.len(), 1);
    assert_eq!(code[0].pattern, "primary_01D_05M");
    assert_eq!(code[0].filename, "COD0OPSULT_20261950000_01D_05M_ORB.SP3");
    assert_eq!(
        code[0].url,
        "https://www.aiub.unibe.ch/download/CODE/COD0OPSULT_20261950000_01D_05M_ORB.SP3"
    );
    assert!(code.iter().all(|candidate| candidate
        .url
        .starts_with("https://www.aiub.unibe.ch/download/CODE/")));
    assert!(allowed_hosts().contains(&"www.aiub.unibe.ch"));

    let catalog_entry = catalog()
        .iter()
        .find(|entry| entry.center == AnalysisCenter::CodUlt)
        .expect("CODE ultra catalog entry");
    assert_eq!(catalog_entry.protocol, ArchiveProtocol::Https);
    assert_eq!(catalog_entry.host, "www.aiub.unibe.ch");
    assert_eq!(catalog_entry.root_url, "https://www.aiub.unibe.ch/download");

    let gfz_target = ProductDateTime::new(date(2026, 7, 12), 10, 0, 0).expect("target");
    let gfz_issues =
        sidereon_core::data::ultra_issue_candidates(AnalysisCenter::GfzUlt, gfz_target)
            .expect("GFZ issues");
    assert_eq!(gfz_issues[0].issue, "0900");
}

#[test]
fn ultra_sp3_defaults_and_candidate_order_follow_issue_cadence_eras() {
    let esa_transition = date(2025, 2, 2);
    assert_eq!(
        default_sample_for_date(AnalysisCenter::EsaUlt, ProductType::Sp3, esa_transition),
        Ok("15M")
    );
    let esa_0600 = ops_ultra_sp3(AnalysisCenter::EsaUlt, esa_transition, None, Some("0600"))
        .expect("last ESA 15M issue");
    assert_eq!(esa_0600.sample, "15M");
    assert_eq!(
        esa_0600.canonical_filename().expect("0600 filename"),
        "ESA0OPSULT_20250330600_02D_15M_ORB.SP3"
    );
    let esa_1200 = ops_ultra_sp3(AnalysisCenter::EsaUlt, esa_transition, None, Some("1200"))
        .expect("first ESA 05M issue");
    assert_eq!(esa_1200.sample, "05M");
    assert_eq!(
        esa_1200.canonical_filename().expect("1200 filename"),
        "ESA0OPSULT_20250331200_02D_05M_ORB.SP3"
    );

    let esa_0600_locations = ultra_sp3_locations(AnalysisCenter::EsaUlt, esa_transition, "0600")
        .expect("ESA 0600 candidates");
    assert_eq!(esa_0600_locations.len(), 1);
    assert_eq!(esa_0600_locations[0].pattern, "primary_02D_15M");
    let esa_1200_locations = ultra_sp3_locations(AnalysisCenter::EsaUlt, esa_transition, "1200")
        .expect("ESA 1200 candidates");
    assert_eq!(esa_1200_locations.len(), 1);
    assert_eq!(esa_1200_locations[0].pattern, "primary_02D_05M");

    let gfz_last_15m = date(2021, 5, 15);
    let gfz_first_5m = date(2021, 5, 16);
    assert_eq!(
        default_sample_for_date(AnalysisCenter::GfzUlt, ProductType::Sp3, gfz_last_15m),
        Ok("15M")
    );
    assert_eq!(
        default_sample_for_date(AnalysisCenter::GfzUlt, ProductType::Sp3, gfz_first_5m),
        Ok("05M")
    );
    assert_eq!(
        ops_ultra_sp3(AnalysisCenter::GfzUlt, gfz_last_15m, None, Some("2100"))
            .expect("last GFZ 15M default")
            .sample,
        "15M"
    );
    assert_eq!(
        ops_ultra_sp3(AnalysisCenter::GfzUlt, gfz_first_5m, None, Some("0000"))
            .expect("first GFZ 05M default")
            .sample,
        "05M"
    );
    let gfz_legacy_locations = ultra_sp3_locations(AnalysisCenter::GfzUlt, gfz_last_15m, "2100")
        .expect("GFZ legacy candidates");
    assert_eq!(gfz_legacy_locations.len(), 1);
    assert_eq!(gfz_legacy_locations[0].pattern, "primary_02D_15M");
    let gfz_current_locations = ultra_sp3_locations(AnalysisCenter::GfzUlt, gfz_first_5m, "0000")
        .expect("GFZ current candidates");
    assert_eq!(gfz_current_locations.len(), 1);
    assert_eq!(gfz_current_locations[0].pattern, "primary_02D_05M");

    let gfz_overlap = ultra_sp3_locations(AnalysisCenter::GfzUlt, gfz_last_15m, "0000")
        .expect("GFZ cataloged overlap");
    assert_eq!(gfz_overlap.len(), 2);
    assert_eq!(gfz_overlap[0].pattern, "primary_02D_15M");
    assert_eq!(gfz_overlap[1].pattern, "alternate_02D_05M");
    assert!(gfz_overlap.iter().all(|location| location.span == "02D"));

    // Candidate enumeration must round-trip through the same single-product
    // catalog constructor at every evidenced cadence boundary.
    for (center, product_date, issue) in [
        (AnalysisCenter::IgsUlt, date(2026, 7, 12), "1800"),
        (AnalysisCenter::CodUlt, date(2026, 7, 14), "0000"),
        (AnalysisCenter::EsaUlt, esa_transition, "0600"),
        (AnalysisCenter::EsaUlt, esa_transition, "1200"),
        (AnalysisCenter::GfzUlt, gfz_last_15m, "0000"),
        (AnalysisCenter::GfzUlt, gfz_last_15m, "2100"),
        (AnalysisCenter::GfzUlt, gfz_first_5m, "0000"),
    ] {
        for candidate in
            ultra_sp3_locations(center, product_date, issue).expect("cataloged candidates")
        {
            let spec = ops_ultra_sp3(center, product_date, Some(&candidate.sample), Some(issue))
                .expect("single-product constructor");
            let identity = spec.identity().expect("identity");
            assert_eq!(candidate.filename, spec.canonical_filename().expect("name"));
            assert_eq!(candidate.url, spec.archive_url().expect("URL"));
            assert_eq!(candidate.span, identity.span);
            assert_eq!(candidate.sample, identity.sample);
        }
    }
}

#[test]
fn sp3_content_start_convention_is_product_and_issue_aware() {
    assert_eq!(
        sp3_content_start_convention(AnalysisCenter::GfzUlt, date(2022, 9, 6), Some("2100")),
        Ok(Sp3ContentStartConvention::FilenameEpochMinusOneDay)
    );
    assert_eq!(
        sp3_content_start_convention(AnalysisCenter::GfzUlt, date(2022, 9, 8), Some("0600")),
        Ok(Sp3ContentStartConvention::FilenameEpochMinusOneDay)
    );
    assert_eq!(
        sp3_content_start_convention(AnalysisCenter::GfzUlt, date(2022, 9, 8), Some("0900")),
        Ok(Sp3ContentStartConvention::FilenameEpoch)
    );
    assert_eq!(
        sp3_content_start_convention(AnalysisCenter::GfzUlt, date(2022, 9, 9), Some("0000")),
        Ok(Sp3ContentStartConvention::FilenameEpoch)
    );
    assert_eq!(
        Sp3ContentStartConvention::FilenameEpochMinusOneDay.content_start_offset_s(),
        -86_400
    );
    assert_eq!(
        Sp3ContentStartConvention::FilenameEpochMinusOneDay.code(),
        "filename_epoch_minus_one_day"
    );

    assert!(matches!(
        sp3_content_start_convention(AnalysisCenter::GfzUlt, date(2022, 9, 8), Some("0130")),
        Err(DataCatalogError::UnsupportedIssue { .. })
    ));
    assert_eq!(
        sp3_content_start_convention(AnalysisCenter::Gfz, date(2022, 9, 8), Some("0000")),
        Err(DataCatalogError::UnexpectedIssue {
            center: AnalysisCenter::Gfz,
        })
    );
}

#[test]
fn unsupported_cadence_is_rejected_before_filename_or_url_derivation() {
    let cases = [
        UnsupportedCadenceCase {
            center: AnalysisCenter::Igs,
            product_date: date(2026, 6, 15),
            issue: None,
            expected_samples: &["15M"],
            rejected_sample: "05M",
        },
        UnsupportedCadenceCase {
            center: AnalysisCenter::Esa,
            product_date: date(2026, 6, 15),
            issue: None,
            expected_samples: &["05M"],
            rejected_sample: "15M",
        },
        UnsupportedCadenceCase {
            center: AnalysisCenter::Cod,
            product_date: date(2026, 6, 15),
            issue: None,
            expected_samples: &["05M"],
            rejected_sample: "15M",
        },
        UnsupportedCadenceCase {
            center: AnalysisCenter::Gfz,
            product_date: date(2026, 6, 15),
            issue: None,
            expected_samples: &["05M"],
            rejected_sample: "15M",
        },
        UnsupportedCadenceCase {
            center: AnalysisCenter::IgsUlt,
            product_date: date(2026, 7, 19),
            issue: Some("1200"),
            expected_samples: &["15M"],
            rejected_sample: "05M",
        },
        UnsupportedCadenceCase {
            center: AnalysisCenter::CodUlt,
            product_date: date(2026, 7, 19),
            issue: Some("0000"),
            expected_samples: &["05M"],
            rejected_sample: "15M",
        },
        UnsupportedCadenceCase {
            center: AnalysisCenter::EsaUlt,
            product_date: date(2026, 7, 19),
            issue: Some("1200"),
            expected_samples: &["05M"],
            rejected_sample: "15M",
        },
        UnsupportedCadenceCase {
            center: AnalysisCenter::GfzUlt,
            product_date: date(2026, 7, 19),
            issue: Some("0300"),
            expected_samples: &["05M"],
            rejected_sample: "15M",
        },
        // Boundary controls from the live matrix: the GFZ rapid cadence
        // transition and the one overlapping GFZ-ultra issue must be exact.
        UnsupportedCadenceCase {
            center: AnalysisCenter::Gfz,
            product_date: date(2021, 5, 17),
            issue: None,
            expected_samples: &["15M"],
            rejected_sample: "05M",
        },
        UnsupportedCadenceCase {
            center: AnalysisCenter::GfzUlt,
            product_date: date(2021, 5, 15),
            issue: Some("0300"),
            expected_samples: &["15M"],
            rejected_sample: "05M",
        },
        UnsupportedCadenceCase {
            center: AnalysisCenter::EsaUlt,
            product_date: date(2025, 2, 2),
            issue: Some("0600"),
            expected_samples: &["15M"],
            rejected_sample: "05M",
        },
        UnsupportedCadenceCase {
            center: AnalysisCenter::EsaUlt,
            product_date: date(2025, 2, 2),
            issue: Some("1200"),
            expected_samples: &["05M"],
            rejected_sample: "15M",
        },
    ];

    for case in cases {
        assert_eq!(
            supported_samples(case.center, ProductType::Sp3, case.product_date, case.issue,),
            Ok(case.expected_samples),
        );
        let expected = DataCatalogError::UnsupportedSample {
            center: case.center,
            product_type: ProductType::Sp3,
            sample: case.rejected_sample.to_string(),
        };
        let construction = if let Some(issue) = case.issue {
            ops_ultra_sp3(
                case.center,
                case.product_date,
                Some(case.rejected_sample),
                Some(issue),
            )
        } else {
            mgex_sp3(case.center, case.product_date, Some(case.rejected_sample))
        };
        assert_eq!(construction.unwrap_err(), expected);
        assert_eq!(
            canonical_filename(
                case.center,
                ProductType::Sp3,
                case.product_date,
                Some(case.rejected_sample),
                case.issue,
            )
            .unwrap_err(),
            expected
        );
        assert_eq!(
            archive_url(
                case.center,
                ProductType::Sp3,
                case.product_date,
                Some(case.rejected_sample),
                case.issue,
            )
            .unwrap_err(),
            expected
        );
    }
}

#[test]
fn supported_samples_are_date_and_issue_aware_for_every_sp3_line() {
    let cases: &[(AnalysisCenter, ProductDate, Option<&str>, &[&str])] = &[
        (AnalysisCenter::Igs, date(2026, 6, 15), None, &["15M"]),
        (AnalysisCenter::Esa, date(2026, 6, 15), None, &["05M"]),
        (AnalysisCenter::Cod, date(2026, 6, 15), None, &["05M"]),
        (
            AnalysisCenter::IgsUlt,
            date(2026, 7, 19),
            Some("1200"),
            &["15M"],
        ),
        (
            AnalysisCenter::CodUlt,
            date(2026, 7, 19),
            Some("0000"),
            &["05M"],
        ),
        (AnalysisCenter::Gfz, date(2021, 5, 17), None, &["15M"]),
        (AnalysisCenter::Gfz, date(2021, 5, 18), None, &["05M"]),
        (
            AnalysisCenter::EsaUlt,
            date(2025, 2, 2),
            Some("0600"),
            &["15M"],
        ),
        (
            AnalysisCenter::EsaUlt,
            date(2025, 2, 2),
            Some("1200"),
            &["05M"],
        ),
        (
            AnalysisCenter::GfzUlt,
            date(2021, 5, 14),
            Some("0000"),
            &["15M"],
        ),
        (
            AnalysisCenter::GfzUlt,
            date(2021, 5, 15),
            Some("0000"),
            &["15M", "05M"],
        ),
        (
            AnalysisCenter::GfzUlt,
            date(2021, 5, 15),
            Some("2100"),
            &["15M"],
        ),
        (
            AnalysisCenter::GfzUlt,
            date(2021, 5, 16),
            Some("0000"),
            &["05M"],
        ),
    ];
    for (center, product_date, issue, expected) in cases {
        assert_eq!(
            supported_samples(*center, ProductType::Sp3, *product_date, *issue),
            Ok(*expected),
            "{center:?} {product_date:?} issue {issue:?}",
        );
    }

    assert_eq!(
        ops_ultra_sp3(
            AnalysisCenter::GfzUlt,
            date(2021, 5, 15),
            Some("05M"),
            Some("2100"),
        ),
        Err(DataCatalogError::UnsupportedSample {
            center: AnalysisCenter::GfzUlt,
            product_type: ProductType::Sp3,
            sample: "05M".to_string(),
        })
    );
}

#[test]
fn supported_samples_cover_every_current_catalog_product_family() {
    let product_date = date(2026, 7, 19);
    for entry in catalog() {
        let issue = entry.issues.first().copied();
        for convention in entry.products {
            assert_eq!(
                supported_samples(entry.center, convention.product_type, product_date, issue,),
                Ok(&[convention.default_sample][..]),
                "{:?} {:?}",
                entry.center,
                convention.product_type,
            );

            let unsupported = if convention.default_sample == "05M" {
                "15M"
            } else {
                "05M"
            };
            assert_eq!(
                canonical_filename(
                    entry.center,
                    convention.product_type,
                    product_date,
                    Some(unsupported),
                    issue,
                ),
                Err(DataCatalogError::UnsupportedSample {
                    center: entry.center,
                    product_type: convention.product_type,
                    sample: unsupported.to_string(),
                }),
                "{:?} {:?}",
                entry.center,
                convention.product_type,
            );

            let mut identity = product(
                entry.center,
                convention.product_type,
                product_date,
                None,
                issue,
            )
            .expect("catalog product")
            .identity()
            .expect("catalog identity");
            let unsupported_span = if convention.span == "01D" {
                "02D"
            } else {
                "01D"
            };
            identity.span = unsupported_span.to_string();
            identity.official_filename = identity.official_filename.replacen(
                &format!("_{}_", convention.span),
                &format!("_{unsupported_span}_"),
                1,
            );
            assert_eq!(
                identity.validate(),
                Err(DataCatalogError::InconsistentProductIdentity { field: "span" }),
                "{:?} {:?}",
                entry.center,
                convention.product_type,
            );
        }
    }
}

#[test]
#[ignore = "network test for AIUB's current CODE ultra-rapid object store"]
fn live_aiub_code_ultra_day_195_downloads_and_parses_as_sp3() {
    let candidate = ultra_sp3_locations(AnalysisCenter::CodUlt, date(2026, 7, 14), "0000")
        .expect("CODE candidates")
        .remove(0);
    assert_eq!(candidate.pattern, "primary_01D_05M");

    let response = Command::new("curl")
        .args([
            "--http1.1",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "2",
            &candidate.url,
        ])
        .output()
        .expect("run curl");
    assert!(
        response.status.success(),
        "curl failed for {}: {}",
        candidate.url,
        String::from_utf8_lossy(&response.stderr)
    );
    assert!(response.stdout.starts_with(b"#dP"));
    assert_eq!(response.stdout.len(), 1_473_962);

    let sp3 = sidereon_core::ephemeris::Sp3::parse(&response.stdout)
        .expect("downloaded CODE object parses as SP3");
    assert_eq!(sp3.epoch_count(), 289);
    assert_eq!(sp3.header.epoch_interval_s, 300.0);
}

#[test]
fn free_functions_derive_string_identical_names_and_urls() {
    let name = canonical_filename(
        AnalysisCenter::GfzUlt,
        ProductType::Sp3,
        date(2024, 9, 3),
        None,
        Some("1200"),
    )
    .expect("filename");
    assert_eq!(name, "GFZ0OPSULT_20242471200_02D_05M_ORB.SP3");

    let url = archive_url(
        AnalysisCenter::GfzUlt,
        ProductType::Sp3,
        date(2024, 9, 3),
        None,
        Some("1200"),
    )
    .expect("url");
    assert_eq!(
        url,
        "https://isdc-data.gfz.de/gnss/products/ultra/w2330/GFZ0OPSULT_20242471200_02D_05M_ORB.SP3.gz"
    );
}

#[test]
fn date_from_gps_week_day_can_drive_product_derivation() {
    let date = ProductDate::from_gps_week_day(2111, 3).expect("week/day date");
    assert_eq!(date, ProductDate::new(2020, 6, 24).expect("date"));

    let name = canonical_filename(AnalysisCenter::Esa, ProductType::Sp3, date, None, None)
        .expect("filename");
    assert_eq!(name, "ESA0MGNFIN_20201760000_01D_05M_ORB.SP3");
}

#[test]
fn pure_issue_and_ionex_candidate_selection_matches_bindings() {
    let target = ProductDateTime::new(date(2024, 9, 3), 13, 0, 0).expect("target");
    let available = [
        UltraIssue::new(date(2024, 9, 3), "0000").expect("issue"),
        UltraIssue::new(date(2024, 9, 3), "0600").expect("issue"),
    ];
    let selected = latest_ops_ultra_sp3(AnalysisCenter::GfzUlt, target, None, Some(&available))
        .expect("latest available product");
    assert_eq!(
        selected.canonical_filename().expect("filename"),
        "GFZ0OPSULT_20242470600_02D_05M_ORB.SP3"
    );

    let candidates =
        gim_date_candidates(AnalysisCenter::CodPrd1, date(2026, 6, 14), 1).expect("candidates");
    assert_eq!(candidates, vec![date(2026, 6, 14), date(2026, 6, 13)]);
}

#[test]
fn skadi_source_entry_and_host_allowlist_are_cataloged() {
    let source = skadi_source_entry();
    assert_eq!(source.protocol, ArchiveProtocol::Https);
    assert_eq!(source.host, "s3.amazonaws.com");
    assert_eq!(source.compression, ArchiveCompression::Gzip);
    assert_eq!(source.compression.as_str(), "gzip");
    assert_eq!(
        source.root_url,
        "https://s3.amazonaws.com/elevation-tiles-prod"
    );
    assert!(allowed_hosts().contains(&"s3.amazonaws.com"));
}

#[test]
fn celestrak_space_weather_catalog_entry_and_paths_are_stable() {
    let source = space_weather_source_entry();
    assert_eq!(source.protocol, ArchiveProtocol::Https);
    assert_eq!(source.host, "celestrak.org");
    assert_eq!(source.compression, ArchiveCompression::None);
    assert_eq!(source.compression.as_str(), "none");
    assert_eq!(source.root_url, "https://celestrak.org/SpaceData");
    assert!(allowed_hosts().contains(&"celestrak.org"));

    assert_eq!(SpaceWeatherProduct::All.code(), "sw_all");
    assert_eq!(
        SpaceWeatherProduct::from_code("sw_last5"),
        Some(SpaceWeatherProduct::Last5Years)
    );
    assert_eq!("sw_all".parse(), Ok(SpaceWeatherProduct::All));
    assert_eq!(
        "bad".parse::<SpaceWeatherProduct>(),
        Err(DataCatalogError::UnknownProductType("bad".to_string()))
    );
    assert_eq!(
        space_weather_filename(SpaceWeatherProduct::All),
        "SW-All.csv"
    );
    assert_eq!(
        space_weather_filename(SpaceWeatherProduct::Last5Years),
        "SW-Last5Years.csv"
    );
    assert_eq!(
        space_weather_archive_url(SpaceWeatherProduct::All),
        "https://celestrak.org/SpaceData/SW-All.csv"
    );
    assert_eq!(
        space_weather_archive_url(SpaceWeatherProduct::Last5Years),
        "https://celestrak.org/SpaceData/SW-Last5Years.csv"
    );
    assert_eq!(
        space_weather_cache_relpath(SpaceWeatherProduct::All),
        "space-weather/SW-All.csv"
    );
    assert_eq!(
        space_weather_cache_relpath(SpaceWeatherProduct::Last5Years),
        "space-weather/SW-Last5Years.csv"
    );
}

#[test]
fn skadi_tile_and_dted_derivation_match_known_tile_ids() {
    assert_eq!(skadi_tile_id(36, -107).expect("tile id"), "N36W107");
    assert_eq!(skadi_band(36).expect("band"), "N36");
    assert_eq!(
        skadi_archive_url(36, -107).expect("url"),
        "https://s3.amazonaws.com/elevation-tiles-prod/skadi/N36/N36W107.hgt.gz"
    );
    assert_eq!(
        dted_tile_filename(36, -107).expect("filename"),
        "n36_w107_1arc_v3.dt2"
    );
    assert_eq!(dted_block_dir(36, -107).expect("block"), "n30_w100");
    assert_eq!(
        dted_cache_relpath(36, -107).expect("relative path"),
        "n30_w100/n36_w107_1arc_v3.dt2"
    );

    assert_eq!(skadi_tile_id(-1, 10).expect("tile id"), "S01E010");
    assert_eq!(skadi_band(-1).expect("band"), "S01");
    assert_eq!(dted_block_dir(-1, 10).expect("block"), "s00_e010");
    assert_eq!(
        skadi_archive_url(-1, 10).expect("url"),
        "https://s3.amazonaws.com/elevation-tiles-prod/skadi/S01/S01E010.hgt.gz"
    );

    assert_eq!(dted_block_dir(32, -117).expect("block"), "n30_w110");
    assert_eq!(dted_block_dir(43, -112).expect("block"), "n40_w110");
    assert_eq!(dted_block_dir(20, -103).expect("block"), "n20_w100");
}

#[test]
fn southern_and_western_hemisphere_tiles_floor_to_sw_corner() {
    // A fractional coordinate names the tile at its floored (south-west) integer
    // corner. DTED block directories use the signed tile index hemisphere and
    // truncate the absolute index magnitude to a ten-degree bucket.

    // Southern latitude, western longitude.
    assert_eq!(
        terrain_tile_index(-32.83, -117.12).expect("index"),
        (-33, -118)
    );
    assert_eq!(skadi_tile_id(-33, -118).expect("tile id"), "S33W118");
    assert_eq!(skadi_band(-33).expect("band"), "S33");
    assert_eq!(
        skadi_archive_url(-33, -118).expect("url"),
        "https://s3.amazonaws.com/elevation-tiles-prod/skadi/S33/S33W118.hgt.gz"
    );
    assert_eq!(
        dted_tile_filename(-33, -118).expect("filename"),
        "s33_w118_1arc_v3.dt2"
    );
    assert_eq!(dted_block_dir(-33, -118).expect("block"), "s30_w110");
    assert_eq!(
        dted_cache_relpath(-33, -118).expect("relpath"),
        "s30_w110/s33_w118_1arc_v3.dt2"
    );

    // Southern latitude, eastern longitude.
    assert_eq!(terrain_tile_index(-33.92, 18.42).expect("index"), (-34, 18));
    assert_eq!(skadi_tile_id(-34, 18).expect("tile id"), "S34E018");
    assert_eq!(dted_block_dir(-34, 18).expect("block"), "s30_e010");
    assert_eq!(
        dted_cache_relpath(-34, 18).expect("relpath"),
        "s30_e010/s34_e018_1arc_v3.dt2"
    );

    // Just south and west of the origin: the floored corner is -1, not 0.
    assert_eq!(terrain_tile_index(-0.5, -0.5).expect("index"), (-1, -1));
    assert_eq!(skadi_tile_id(-1, -1).expect("tile id"), "S01W001");
    assert_eq!(dted_block_dir(-1, -1).expect("block"), "s00_w000");

    // Northern and eastern control: the same flooring rule, no sign flip.
    assert_eq!(terrain_tile_index(45.5, 10.5).expect("index"), (45, 10));
    assert_eq!(skadi_tile_id(45, 10).expect("tile id"), "N45E010");
    assert_eq!(dted_block_dir(45, 10).expect("block"), "n40_e010");
}

#[test]
fn dted_block_dir_truncates_signed_indices_to_observed_buckets() {
    assert_eq!(dted_block_dir(32, -110).expect("block"), "n30_w110");
    assert_eq!(dted_block_dir(32, -111).expect("block"), "n30_w110");
    assert_eq!(dted_block_dir(32, -1).expect("block"), "n30_w000");
    assert_eq!(dted_block_dir(32, -10).expect("block"), "n30_w010");
    assert_eq!(dted_block_dir(1, 1).expect("block"), "n00_e000");
    assert_eq!(dted_block_dir(-1, 1).expect("block"), "s00_e000");
    assert_ne!(
        dted_block_dir(1, 1).expect("north block"),
        dted_block_dir(-1, 1).expect("south block")
    );
}

#[test]
fn dted_block_dir_matches_observed_block_layout_fixture() {
    let mut checked = 0usize;
    for (line_index, line) in include_str!("fixtures/dted/observed_block_layout.txt")
        .lines()
        .enumerate()
    {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let mut fields = line.split_whitespace();
        let tile_stem = fields.next().expect("observed tile stem");
        let observed_block = fields.next().expect("observed block dir");
        assert!(
            fields.next().is_none(),
            "unexpected field in observed layout line {}",
            line_index + 1
        );

        let (lat_index, lon_index) = parse_observed_dted_tile_stem(tile_stem);
        let derived = dted_block_dir(lat_index, lon_index).expect("derived block dir");
        assert_eq!(
            derived,
            observed_block,
            "observed layout line {}",
            line_index + 1
        );
        checked += 1;
    }
    assert_eq!(checked, 888);
}

fn parse_observed_dted_tile_stem(stem: &str) -> (i32, i32) {
    let mut parts = stem.split('_');
    let lat = parts.next().expect("latitude token");
    let lon = parts.next().expect("longitude token");
    assert_eq!(parts.next(), Some("1arc"));
    assert_eq!(parts.next(), Some("v3"));
    assert_eq!(parts.next(), None);

    (
        parse_signed_index(lat, 'n', 's'),
        parse_signed_index(lon, 'e', 'w'),
    )
}

fn parse_signed_index(token: &str, positive: char, negative: char) -> i32 {
    let mut chars = token.chars();
    let hemi = chars.next().expect("hemisphere");
    let magnitude = chars.as_str().parse::<i32>().expect("index magnitude");
    match hemi {
        h if h == positive => magnitude,
        h if h == negative => -magnitude,
        _ => panic!("unexpected hemisphere token {token}"),
    }
}

#[test]
fn parse_skadi_tile_id_validates_format_and_range() {
    assert_eq!(
        parse_skadi_tile_id("N36W107").expect("parsed tile"),
        (36, -107)
    );
    assert_eq!(
        parse_skadi_tile_id("S01E010").expect("parsed tile"),
        (-1, 10)
    );
    assert_eq!(
        parse_skadi_tile_id("N90E000"),
        Err(DataCatalogError::InvalidTileIndex {
            lat_index: 90,
            lon_index: 0
        })
    );
    assert_eq!(
        parse_skadi_tile_id("S00E010"),
        Err(DataCatalogError::InvalidTileId("S00E010".to_string()))
    );
    assert_eq!(
        parse_skadi_tile_id("n36w107"),
        Err(DataCatalogError::InvalidTileId("n36w107".to_string()))
    );
}

#[test]
fn terrain_tile_index_matches_reader_grid_and_clamps_upper_edges() {
    assert_eq!(
        terrain_tile_index(36.75, -106.25).expect("tile index"),
        (36, -107)
    );
    assert_eq!(
        terrain_tile_index(-0.25, 10.9).expect("tile index"),
        (-1, 10)
    );
    assert_eq!(
        terrain_tile_index(90.0, 180.0).expect("upper edge tile index"),
        (89, 179)
    );
    assert_eq!(
        terrain_tile_index(-90.0, -180.0).expect("lower edge tile index"),
        (-90, -180)
    );
    assert_eq!(
        terrain_tile_index(f64::NAN, -106.5),
        Err(DataCatalogError::InvalidCoordinate {
            lat_deg_bits: f64::NAN.to_bits(),
            lon_deg_bits: (-106.5f64).to_bits()
        })
    );
    assert_eq!(
        skadi_tile_id(90, 0),
        Err(DataCatalogError::InvalidTileIndex {
            lat_index: 90,
            lon_index: 0
        })
    );
}

/// The whole-tree CSV can repeat a path, and the archive only reports an
/// mtime on some of those rows. Deduplication must therefore keep one object
/// per path, in listing order, and let a later row supply an `observed_at`
/// the first row left empty. This pins that contract independently of how the
/// duplicate lookup is implemented: the lookup is indexed rather than a scan
/// over everything already parsed, because the live AIUB listing is ~426k
/// rows and scanning is quadratic.
#[test]
fn parse_archive_listing_dedupes_by_path_in_listing_order() {
    let body = concat!(
        "CODE/a.SP3;10;;x\n",
        "CODE/b.SP3;20;2026-01-02 03:04:05;x\n",
        "CODE/a.SP3;10;2026-01-01 00:00:00;x\n",
        "CODE/c.SP3;30;-1;x\n",
        "CODE/b.SP3;20;2026-09-09 09:09:09;x\n",
    );
    let objects = parse_archive_listing(body).expect("recognized listing");

    let paths: Vec<&str> = objects.iter().map(|object| object.path.as_str()).collect();
    assert_eq!(paths, ["CODE/a.SP3", "CODE/b.SP3", "CODE/c.SP3"]);

    // First row had no mtime, so the later duplicate fills it.
    assert_eq!(
        objects[0].observed_at.as_deref(),
        Some("2026-01-01 00:00:00")
    );
    // First row already had one, so the later duplicate does not overwrite it.
    assert_eq!(
        objects[1].observed_at.as_deref(),
        Some("2026-01-02 03:04:05")
    );
    // `-1` is the archive's "no mtime" sentinel, not a timestamp.
    assert_eq!(objects[2].observed_at, None);
}

#[test]
fn earth_orientation_catalog_entries_and_hosts_are_stable() {
    use sidereon_core::data::{
        earth_orientation_archive_url, earth_orientation_cache_relpath, earth_orientation_filename,
        EarthOrientationProduct,
    };

    for host in [
        "datacenter.iers.org",
        "hpiers.obspm.fr",
        "maia.usno.navy.mil",
        "data.iana.org",
    ] {
        assert!(allowed_hosts().contains(&host), "missing host {host}");
    }

    for (product, code, filename, url, relpath) in [
        (
            EarthOrientationProduct::Finals2000AAll,
            "finals2000a_all",
            "finals2000A.all",
            "https://datacenter.iers.org/data/9/finals2000A.all",
            "eop/finals2000A.all",
        ),
        (
            EarthOrientationProduct::Finals2000ADaily,
            "finals2000a_daily",
            "finals2000A.daily",
            "https://maia.usno.navy.mil/ser7/finals2000A.daily",
            "eop/finals2000A.daily",
        ),
        (
            EarthOrientationProduct::FinalsAll,
            "finals_all",
            "finals.all",
            "https://datacenter.iers.org/data/7/finals.all",
            "eop/finals.all",
        ),
        (
            EarthOrientationProduct::Eop20C04,
            "eop_20_c04",
            "eopc04.1962-now",
            "https://hpiers.obspm.fr/iers/eop/eopc04/eopc04.1962-now",
            "eop/eopc04.1962-now",
        ),
        (
            EarthOrientationProduct::Eop14C04,
            "eop_14_c04",
            "224_EOP_C04_14.62-NOW.IAU2000A224.txt",
            "https://datacenter.iers.org/data/latestVersion/224_EOP_C04_14.62-NOW.IAU2000A224.txt",
            "eop/224_EOP_C04_14.62-NOW.IAU2000A224.txt",
        ),
        (
            EarthOrientationProduct::IersLeapSecondsList,
            "iers_leap_seconds_list",
            "leap-seconds.list",
            "https://hpiers.obspm.fr/iers/bul/bulc/ntp/leap-seconds.list",
            "eop/iers/leap-seconds.list",
        ),
        (
            EarthOrientationProduct::IanaLeapSecondsList,
            "iana_leap_seconds_list",
            "leap-seconds.list",
            "https://data.iana.org/time-zones/data/leap-seconds.list",
            "eop/iana/leap-seconds.list",
        ),
        (
            EarthOrientationProduct::IersLeapSecondDat,
            "iers_leap_second_dat",
            "Leap_Second.dat",
            "https://hpiers.obspm.fr/iers/bul/bulc/Leap_Second.dat",
            "eop/Leap_Second.dat",
        ),
        (
            EarthOrientationProduct::UsnoTaiUtcDat,
            "usno_tai_utc_dat",
            "tai-utc.dat",
            "https://maia.usno.navy.mil/ser7/tai-utc.dat",
            "eop/tai-utc.dat",
        ),
    ] {
        assert_eq!(product.code(), code);
        assert_eq!(EarthOrientationProduct::from_code(code), Some(product));
        assert_eq!(code.parse(), Ok(product));
        assert_eq!(product.to_string(), code);
        assert_eq!(earth_orientation_filename(product), filename);
        assert_eq!(earth_orientation_archive_url(product), url);
        assert_eq!(earth_orientation_cache_relpath(product), relpath);
    }

    assert_eq!(
        "unknown_eop".parse::<EarthOrientationProduct>(),
        Err(DataCatalogError::UnknownProductType(
            "unknown_eop".to_string()
        ))
    );
}
