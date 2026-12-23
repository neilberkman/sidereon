//! Requests with and without a format version: complete-set check, cache path
//! and lookup of cached entries.

use sidereon_core::data::{
    mgex_clk, mgex_nav, mgex_sp3, ops_ultra_sp3, predicted_ionex, validate_exact_product_set,
    AnalysisCenter, DataCatalogError, DistributionSource, ExactProductSetError, ProductDate,
    ProductIdentity, PRODUCT_CACHE_LAYOUT_ROOT,
};

fn date(year: i32, month: u8, day: u8) -> ProductDate {
    ProductDate::new(year, month, day).expect("date")
}

fn ionex() -> ProductIdentity {
    predicted_ionex(AnalysisCenter::CodPrd1, date(2026, 12, 22), None)
        .expect("product")
        .identity()
        .expect("identity")
}

fn sp3() -> ProductIdentity {
    ops_ultra_sp3(
        AnalysisCenter::EsaUlt,
        date(2026, 10, 30),
        None,
        Some("1800"),
    )
    .expect("product")
    .identity()
    .expect("identity")
}

fn with_version(identity: &ProductIdentity, version: &str) -> ProductIdentity {
    let mut stated = identity.clone();
    stated.format_version = Some(version.to_string());
    stated
}

/// Two products with three versions each, in sorting order.
fn products() -> [(ProductIdentity, [&'static str; 3]); 2] {
    [
        (ionex(), ["IONEX-1.0", "IONEX-1.1", "IONEX-1.2"]),
        (sp3(), ["SP3-b", "SP3-c", "SP3-d"]),
    ]
}

/// `o` is the open identity, `c`, `d` and `e` state a version.
fn identities(letters: &str, product: &ProductIdentity, versions: &[&str]) -> Vec<ProductIdentity> {
    letters
        .split_whitespace()
        .map(|letter| match letter {
            "o" => product.clone(),
            "c" => with_version(product, versions[0]),
            "d" => with_version(product, versions[1]),
            "e" => with_version(product, versions[2]),
            other => panic!("unknown letter {other}"),
        })
        .collect()
}

fn permutations(items: &[ProductIdentity]) -> Vec<Vec<ProductIdentity>> {
    if items.is_empty() {
        return vec![Vec::new()];
    }
    let mut all = Vec::new();
    for index in 0..items.len() {
        let mut rest = items.to_vec();
        let first = rest.remove(index);
        for mut tail in permutations(&rest) {
            tail.insert(0, first.clone());
            all.push(tail);
        }
    }
    all
}

struct Case {
    number: u8,
    expected: &'static str,
    available: &'static str,
    /// Missing, unexpected, duplicate expected, duplicate available.
    mismatch: Option<[&'static str; 4]>,
}

const fn case(
    number: u8,
    expected: &'static str,
    available: &'static str,
    mismatch: Option<[&'static str; 4]>,
) -> Case {
    Case {
        number,
        expected,
        available,
        mismatch,
    }
}

const CASES: [Case; 23] = [
    case(1, "o", "c", None),
    case(2, "o", "o", None),
    case(3, "c", "c", None),
    case(4, "c", "d", Some(["c", "d", "", ""])),
    case(5, "c", "o", Some(["c", "o", "", ""])),
    case(6, "o", "", Some(["o", "", "", ""])),
    case(7, "o", "c d", Some(["o", "c d", "", ""])),
    case(8, "o", "c d e", Some(["o", "c d e", "", ""])),
    case(9, "o", "o c", Some(["o", "o c", "", ""])),
    case(10, "o", "c c", Some(["", "", "", "c"])),
    case(11, "o c", "c", Some(["o", "", "", ""])),
    case(12, "o c", "d", Some(["c", "", "", ""])),
    case(13, "o c", "c d", None),
    case(14, "o c", "d e", Some(["o c", "d e", "", ""])),
    case(15, "o c", "c d e", Some(["o", "d e", "", ""])),
    case(16, "o c", "o c", None),
    case(17, "o c", "o", Some(["c", "", "", ""])),
    case(18, "o o", "c", Some(["", "", "o", ""])),
    case(19, "o o", "c d", Some(["o", "c d", "o", ""])),
    case(20, "c d", "c d", None),
    case(21, "c d", "c", Some(["d", "", "", ""])),
    case(22, "c", "c d", Some(["", "d", "", ""])),
    case(23, "c c", "c", Some(["", "", "c", ""])),
];

#[test]
fn set_check_follows_the_version_table_in_every_order() {
    for (product, versions) in products() {
        for case in &CASES {
            let list = |letters| identities(letters, &product, &versions);
            let wanted = match case.mismatch {
                None => Ok(()),
                Some([missing, unexpected, duplicate_expected, duplicate_available]) => {
                    Err(ExactProductSetError::Mismatch {
                        missing: list(missing),
                        unexpected: list(unexpected),
                        duplicate_expected: list(duplicate_expected),
                        duplicate_available: list(duplicate_available),
                    })
                }
            };
            for expected in permutations(&list(case.expected)) {
                for available in permutations(&list(case.available)) {
                    assert_eq!(
                        validate_exact_product_set(&expected, &available),
                        wanted,
                        "case {} with {}",
                        case.number,
                        product.official_filename
                    );
                }
            }
        }
    }
}

#[test]
fn set_check_keeps_products_apart() {
    let (ionex, sp3) = (ionex(), sp3());
    let ionex_10 = with_version(&ionex, "IONEX-1.0");
    let sp3_c = with_version(&sp3, "SP3-c");
    let sp3_d = with_version(&sp3, "SP3-d");

    for expected in permutations(&[ionex.clone(), sp3.clone()]) {
        for available in permutations(&[ionex_10.clone(), sp3_d.clone()]) {
            assert_eq!(validate_exact_product_set(&expected, &available), Ok(()));
        }
        // One ambiguous product does not disturb the other one.
        for available in permutations(&[sp3_c.clone(), ionex_10.clone(), sp3_d.clone()]) {
            assert_eq!(
                validate_exact_product_set(&expected, &available),
                Err(ExactProductSetError::Mismatch {
                    missing: vec![sp3.clone()],
                    unexpected: vec![sp3_c.clone(), sp3_d.clone()],
                    duplicate_expected: vec![],
                    duplicate_available: vec![],
                })
            );
        }
    }

    // Same map date and version, other product line.
    let other_line = predicted_ionex(AnalysisCenter::CodPrd2, date(2026, 12, 21), None)
        .expect("product")
        .identity()
        .expect("identity");
    assert_eq!(other_line.date, ionex.date);
    let other_line = with_version(&other_line, "IONEX-1.0");
    assert_eq!(
        validate_exact_product_set(
            std::slice::from_ref(&ionex),
            std::slice::from_ref(&other_line)
        ),
        Err(ExactProductSetError::Mismatch {
            missing: vec![ionex.clone()],
            unexpected: vec![other_line],
            duplicate_expected: vec![],
            duplicate_available: vec![],
        })
    );

    assert_eq!(
        validate_exact_product_set(&[], std::slice::from_ref(&ionex_10)),
        Err(ExactProductSetError::EmptyExpected)
    );
}

#[test]
fn set_check_refuses_an_empty_version_as_invalid() {
    let open = ionex();
    let empty = with_version(&open, "");
    let source = DataCatalogError::InconsistentProductIdentity {
        field: "format_version",
    };
    assert_eq!(
        validate_exact_product_set(&[open.clone(), empty.clone()], &[]),
        Err(ExactProductSetError::InvalidExpected {
            index: 1,
            source: source.clone()
        })
    );
    assert_eq!(
        validate_exact_product_set(&[open], &[empty]),
        Err(ExactProductSetError::InvalidAvailable { index: 0, source })
    );
}

#[test]
fn set_check_errors_name_the_open_entry() {
    let open = ionex();
    let name = &open.official_filename;
    let key = |identity: &ProductIdentity| identity.key().expect("key");
    let (one, two) = (
        with_version(&open, "IONEX-1.0"),
        with_version(&open, "IONEX-1.1"),
    );
    let text = |expected: &[ProductIdentity], available: &[ProductIdentity]| {
        validate_exact_product_set(expected, available)
            .expect_err("mismatch")
            .to_string()
    };

    assert_eq!(
        text(std::slice::from_ref(&open), &[]),
        format!(
            "exact product set mismatch (missing: {} ({name}, any format version); unexpected: \
             none; duplicate expected: none; duplicate available: none)",
            key(&open)
        )
    );
    assert_eq!(
        text(std::slice::from_ref(&open), &[two.clone(), one.clone()]),
        format!(
            "exact product set mismatch (missing: {} ({name}, any format version); unexpected: \
             {}, {}; duplicate expected: none; duplicate available: none); {name} with any format \
             version matches more than one available product: IONEX-1.0, IONEX-1.1",
            key(&open),
            key(&one),
            key(&two)
        )
    );
    assert!(
        text(std::slice::from_ref(&open), &[one.clone(), open.clone()]).ends_with(&format!(
            "; {name} with any format version matches more than one available product: no format \
             version, IONEX-1.0"
        ))
    );
    // A stated entry reads as its key alone.
    assert_eq!(
        text(std::slice::from_ref(&one), std::slice::from_ref(&two)),
        format!(
            "exact product set mismatch (missing: {}; unexpected: {}; duplicate expected: none; \
             duplicate available: none)",
            key(&one),
            key(&two)
        )
    );
}

#[test]
fn satisfaction_ignores_only_an_unstated_version() {
    for (open, [one, two, _]) in products() {
        let (one, two) = (with_version(&open, one), with_version(&open, two));
        assert_eq!(one.without_format_version(), open);
        assert_eq!(open.without_format_version(), open);

        assert!(open.is_satisfied_by(&open));
        assert!(open.is_satisfied_by(&one));
        assert!(one.is_satisfied_by(&one));
        assert!(!one.is_satisfied_by(&two));
        assert!(!one.is_satisfied_by(&open));

        let mut lower_case = one.clone();
        lower_case.format_version = one.format_version.as_deref().map(str::to_ascii_lowercase);
        assert!(!one.is_satisfied_by(&lower_case));

        let mut other_day = one.clone();
        other_day.date = date(2026, 12, 1);
        assert!(!open.is_satisfied_by(&other_day));
        let mut other_center = one.clone();
        other_center.analysis_center = AnalysisCenter::CodPrd2;
        assert!(!open.is_satisfied_by(&other_center));

        let (direct, cddis) = (DistributionSource::Direct, DistributionSource::NasaCddis);
        assert!(one.is_served_by_cached(direct, direct, &one));
        assert!(open.is_served_by_cached(cddis, cddis, &one));
        assert!(!one.is_served_by_cached(direct, cddis, &one));
        assert!(!one.is_served_by_cached(direct, direct, &two));
        assert!(!one.is_served_by_cached(direct, direct, &open));
    }
}

/// The paths are those of the existing cache layout, computed apart from this
/// crate as SHA-256 over the NUL-separated identity fields.
#[test]
fn product_cache_paths_are_the_layout_of_existing_caches() {
    let path = |identity: &ProductIdentity, source| {
        let path = identity.cache_product_relpath(source).expect("path");
        assert!(path.starts_with(&format!("{PRODUCT_CACHE_LAYOUT_ROOT}/")));
        path
    };
    let (direct, cddis) = (DistributionSource::Direct, DistributionSource::NasaCddis);
    assert_eq!(
        path(&ionex(), direct),
        "products/v1/direct/ionex/cod-predicted-798eaf2df3cfd67ffe84/\
         COD0OPSP0D_20263560000_01D_01H_GIM.INX"
    );
    assert_eq!(
        path(&with_version(&ionex(), "IONEX-1.0"), direct),
        "products/v1/direct/ionex/cod-predicted-2da240244e07c29422bc/\
         COD0OPSP0D_20263560000_01D_01H_GIM.INX"
    );
    assert_eq!(
        path(&sp3(), cddis),
        "products/v1/nasa_cddis/sp3/esa-ultra_rapid-c96602d15ea32ff26c5d/\
         ESA0OPSULT_20263031800_02D_05M_ORB.SP3"
    );
    assert_eq!(
        path(&with_version(&sp3(), "SP3-d"), cddis),
        "products/v1/nasa_cddis/sp3/esa-ultra_rapid-578462b43ebb2c0b42f5/\
         ESA0OPSULT_20263031800_02D_05M_ORB.SP3"
    );
    let cod = mgex_sp3(AnalysisCenter::Cod, date(2026, 7, 12), None)
        .expect("product")
        .identity()
        .expect("identity");
    assert_eq!(
        path(&cod, direct),
        "products/v1/direct/sp3/cod-final-a91258c21fa4860c34ce/\
         COD0MGXFIN_20261930000_01D_05M_ORB.SP3"
    );
    assert_eq!(
        cod.cache_relpath(direct).expect("short path"),
        "products/v1/direct/cod-final-a91258c21fa4860c34ce"
    );

    let mut unsafe_name = ionex();
    unsafe_name.official_filename = "../x".to_string();
    assert!(unsafe_name.cache_product_relpath(direct).is_err());
}

#[test]
fn lookup_alternatives_have_a_fixed_order() {
    let versions = |identity: &ProductIdentity| -> Vec<Option<String>> {
        identity
            .cache_lookup_alternatives()
            .expect("alternatives")
            .into_iter()
            .map(|alternative| {
                assert_eq!(
                    alternative.without_format_version(),
                    identity.without_format_version()
                );
                alternative.format_version
            })
            .collect()
    };
    let known = |names: &[&str]| -> Vec<Option<String>> {
        names.iter().map(|name| Some((*name).to_string())).collect()
    };
    assert_eq!(
        versions(&sp3()),
        known(&["SP3-d", "SP3-c", "SP3-b", "SP3-a"])
    );
    assert_eq!(versions(&ionex()), known(&["IONEX-1.1", "IONEX-1.0"]));
    assert_eq!(versions(&with_version(&sp3(), "SP3-c")), vec![None]);
    assert_eq!(versions(&with_version(&ionex(), "IONEX-1.3")), vec![None]);

    let clock = mgex_clk(AnalysisCenter::Cod, date(2026, 7, 12), None).expect("clock");
    assert!(versions(&clock.identity().expect("identity")).is_empty());
    let nav = mgex_nav(AnalysisCenter::Igs, date(2026, 7, 12), None).expect("navigation");
    assert!(versions(&nav.identity().expect("identity")).is_empty());
    assert!(with_version(&sp3(), "")
        .cache_lookup_alternatives()
        .is_err());
}

#[cfg(unix)]
mod cached {
    use super::*;
    use sidereon_core::exact_cache::ExactProductCache;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    const DIRECT: DistributionSource = DistributionSource::Direct;
    const CDDIS: DistributionSource = DistributionSource::NasaCddis;

    struct CacheRoot(PathBuf);

    impl CacheRoot {
        fn new() -> Self {
            static COUNTER: AtomicU32 = AtomicU32::new(0);
            let root = std::env::temp_dir().join(format!(
                "sidereon-format-version-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&root).expect("cache root");
            Self(root)
        }
    }

    impl Drop for CacheRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn entry(
        root: &Path,
        identity: &ProductIdentity,
        source: DistributionSource,
    ) -> ExactProductCache {
        let path = root.join(identity.cache_product_relpath(source).expect("path"));
        ExactProductCache::new(path, identity.clone(), source).expect("cache")
    }

    /// Commit a product whose content states `version`. The provenance holds
    /// the resolved version.
    fn store(root: &Path, request: &ProductIdentity, source: DistributionSource, version: &str) {
        let cache = entry(root, request, source);
        let stable = cache
            .stable_path()
            .parent()
            .expect("directory")
            .to_path_buf();
        std::fs::create_dir_all(stable).expect("entry directory");
        let guard = cache.lock(Duration::from_secs(10)).expect("lock");
        let content = format!("content {version}");
        cache
            .publish(&guard, content.as_bytes(), b"archive", version.as_bytes())
            .expect("publish");
    }

    /// Own entry first, then the alternatives in their order.
    fn lookup(
        root: &Path,
        request: &ProductIdentity,
        source: DistributionSource,
    ) -> Option<(Option<String>, String)> {
        let mut order = vec![request.clone()];
        order.extend(request.cache_lookup_alternatives().expect("alternatives"));
        order.into_iter().find_map(|identity| {
            let found = entry(root, &identity, source).read().ok()??;
            let version = String::from_utf8(found.provenance).expect("version");
            let resolved = with_version(&identity, &version);
            request
                .is_served_by_cached(source, source, &resolved)
                .then_some((identity.format_version, version))
        })
    }

    fn hit(stored_as: Option<&str>, version: &str) -> Option<(Option<String>, String)> {
        Some((stored_as.map(ToOwned::to_owned), version.to_string()))
    }

    #[test]
    fn open_and_stated_requests_find_each_other() {
        for (open, [c, d, _]) in [
            (ionex(), ["IONEX-1.0", "IONEX-1.1", ""]),
            (sp3(), ["SP3-c", "SP3-d", ""]),
        ] {
            let stated_c = with_version(&open, c);
            let stated_d = with_version(&open, d);

            let root = CacheRoot::new();
            store(&root.0, &open, DIRECT, c);
            assert_eq!(lookup(&root.0, &open, DIRECT), hit(None, c));
            assert_eq!(lookup(&root.0, &stated_c, DIRECT), hit(None, c));
            // Neither another version nor another source is taken instead.
            assert_eq!(lookup(&root.0, &stated_d, DIRECT), None);
            assert_eq!(lookup(&root.0, &stated_c, CDDIS), None);
            assert_eq!(lookup(&root.0, &open, CDDIS), None);

            let root = CacheRoot::new();
            store(&root.0, &stated_c, DIRECT, c);
            assert_eq!(lookup(&root.0, &open, DIRECT), hit(Some(c), c));
            assert_eq!(lookup(&root.0, &stated_d, DIRECT), None);

            // Several versions: the newest, whichever was written first.
            for order in [[&stated_c, &stated_d], [&stated_d, &stated_c]] {
                let root = CacheRoot::new();
                for request in order {
                    let version = request.format_version.clone().expect("version");
                    store(&root.0, request, DIRECT, &version);
                }
                assert_eq!(lookup(&root.0, &open, DIRECT), hit(Some(d), d));
                assert_eq!(lookup(&root.0, &stated_c, DIRECT), hit(Some(c), c));
            }
        }
    }

    #[test]
    fn a_damaged_alternative_is_passed_over() {
        let open = sp3();
        let (stated_c, stated_d) = (with_version(&open, "SP3-c"), with_version(&open, "SP3-d"));
        let root = CacheRoot::new();
        store(&root.0, &stated_c, DIRECT, "SP3-c");
        store(&root.0, &stated_d, DIRECT, "SP3-d");
        let damaged = entry(&root.0, &stated_d, DIRECT);
        let committed = damaged.read().expect("read").expect("entry");
        for file in [
            &committed.product_path,
            &committed.archive_path,
            &committed.provenance_path,
        ] {
            std::fs::write(file, b"damaged").expect("damage");
        }
        assert!(damaged.read().is_err());
        assert_eq!(lookup(&root.0, &open, DIRECT), hit(Some("SP3-c"), "SP3-c"));
        assert!(committed.product_path.is_file());
    }
}
