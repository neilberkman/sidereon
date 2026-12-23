//! Source guard for private copies of the shared finite check, the 3-vector
//! products and the time constants.
//!
//! `validate::finite` (with `finite_slice`) is the crate's finite check, and
//! `astro::math::vec3` holds its 3-vector `dot3`, `cross3` and `norm3` with
//! their borrowed forms. A private copy of one of them drifts: a fix lands in
//! one copy and not in the others. This test scans the crate's source and
//! test files for definitions named `validate_finite`, `dot`, `cross` or
//! `norm`, with their `3` and `v3_` forms, counts them for each file and name,
//! and fails where the counts differ from [`KEPT`].
//!
//! A definition is a function with a body, wherever it is: free or generic, a
//! method or an associated function, in a nested module, in another function or
//! in a macro. A closure bound to one of the names counts too. Comments, string
//! literals and trait functions without a body do not count.
//!
//! The scan goes by name. A copy under a name that says what differs, such as
//! `wide_dot` or `dot3_reverse`, is not found.
//!
//! A caller with its own error type maps `validate::FieldError` into it with
//! a small adapter instead of defining its own check. Each `KEPT` entry
//! computes something the shared function does not: the order of operations
//! of a reference program, a reduction over slices of any length, or another
//! number type. A new entry states what the shared function would change.
//!
//! The lengths of the day and the week and of their halves in seconds, TT - TAI
//! and the numbers of the epochs of J2000, the Modified Julian Date, GPS, BeiDou
//! and Unix time are public constants too. A second scan reads every number in
//! the crate's source, as a constant of its own or inside an expression, decimal
//! or not, and every product of numbers such as `24 * 3_600`. It compares the
//! values with [`TIME_CONSTANTS`], and fails where the counts differ from
//! [`KEPT_NUMBERS`]. The hour and the minute are not in the list, nor are values
//! that a sum or a quotient of numbers gives.
//! Test code is not scanned: a test that writes the number out checks the
//! constant.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "support/rust_tokens.rs"]
mod rust_tokens;

use rust_tokens::{group_end, is_ident, item_end, lex, Lexed, Token};

const NAMES: &[&str] = &[
    "validate_finite",
    "dot",
    "dot3",
    "v3_dot",
    "cross",
    "cross3",
    "v3_cross",
    "norm",
    "norm3",
    "v3_norm",
];

/// The shared definitions themselves.
const SKIPPED: &[&str] = &["src/astro/math/vec3.rs", "src/validate.rs"];

/// Private definitions that stay: the file, the name, how many there are, and
/// why they stay.
const KEPT: &[(&str, &str, usize, &str)] = &[
    (
        "src/araim/graded.rs",
        "dot",
        1,
        "slices of any length, in graded precision",
    ),
    ("src/araim/reliability.rs", "dot", 1, "slices of any length"),
    ("src/araim/tests.rs", "dot", 1, "slices of any length"),
    (
        "src/astro/conjunction.rs",
        "norm",
        1,
        "Hipparchus norm of any number of components, in kilometers from meters",
    ),
    (
        "src/astro/conjunction/plane.rs",
        "cross",
        1,
        "exact integers",
    ),
    ("src/astro/conjunction/plane.rs", "dot", 1, "exact integers"),
    (
        "src/astro/elements.rs",
        "dot",
        1,
        "products in double-double or wider arithmetic",
    ),
    (
        "src/astro/elements.rs",
        "norm",
        1,
        "hypot where the sum of squares could overflow or underflow",
    ),
    (
        "src/astro/equinoctial.rs",
        "norm",
        1,
        "two components, with hypot where the squares could overflow or underflow",
    ),
    (
        "src/astro/iod.rs",
        "v3_cross",
        1,
        "compensated products and sums",
    ),
    (
        "src/astro/iod.rs",
        "v3_dot",
        1,
        "compensated products and sums",
    ),
    (
        "src/astro/lambert.rs",
        "cross",
        1,
        "products in double-double or wider arithmetic",
    ),
    (
        "src/astro/lambert.rs",
        "dot",
        1,
        "products in double-double or wider arithmetic",
    ),
    (
        "src/astro/math/ad.rs",
        "cross",
        4,
        "methods of vectors with derivatives or a wide exponent range",
    ),
    (
        "src/astro/math/ad.rs",
        "dot",
        4,
        "methods of vectors with derivatives or a wide exponent range",
    ),
    (
        "src/astro/math/ad.rs",
        "norm",
        3,
        "methods of vectors with derivatives or a wide exponent range",
    ),
    (
        "src/astro/math/exact/mod.rs",
        "dot",
        1,
        "slices of any length, products in double-double or wider arithmetic",
    ),
    (
        "src/astro/math/least_squares.rs",
        "dot",
        1,
        "slices of any length, for the solver's linear algebra",
    ),
    (
        "src/astro/math/wide.rs",
        "cross",
        1,
        "Hipparchus Vector3D.crossProduct: compensated linearCombination",
    ),
    (
        "src/astro/relative.rs",
        "cross",
        1,
        "double-double or ball arithmetic",
    ),
    (
        "src/astro/relative.rs",
        "dot",
        1,
        "double-double or ball arithmetic",
    ),
    (
        "src/dop/mod.rs",
        "norm",
        1,
        "nested hypot over slices of any length",
    ),
    (
        "src/ionex/nequick_g.rs",
        "norm3",
        1,
        "components scaled by the largest one",
    ),
    (
        "src/ionex/nequick_g/exact.rs",
        "cross",
        1,
        "double-double or wider arithmetic",
    ),
    (
        "src/ionex/nequick_g/exact.rs",
        "dot",
        1,
        "double-double or wider arithmetic",
    ),
    (
        "src/precise_positioning/rtklib_ppp/residuals.rs",
        "dot",
        1,
        "RTKLIB dot: summed from the last element to the first",
    ),
    (
        "src/precise_positioning/rtklib_ppp/residuals.rs",
        "norm",
        1,
        "RTKLIB norm: square root of the reverse-order dot",
    ),
    ("src/quality.rs", "dot", 1, "slices of any length"),
    (
        "src/rtk_filter/relpos.rs",
        "dot",
        1,
        "RTKLIB dot: summed from the last element to the first",
    ),
    (
        "src/rtk_filter/relpos.rs",
        "norm",
        1,
        "RTKLIB norm: square root of the reverse-order dot",
    ),
    (
        "src/rtk_filter/relpos_tide.rs",
        "norm3",
        1,
        "RTKLIB norm over three elements, last to first",
    ),
    (
        "src/source_localization.rs",
        "dot",
        1,
        "slices of any length",
    ),
    (
        "src/spp/centre_certificate.rs",
        "dot",
        1,
        "interval arithmetic",
    ),
    (
        "src/spp/regional_certificate.rs",
        "norm",
        1,
        "directed rounding for a certified bound",
    ),
    (
        "src/spp/stiff_lsq.rs",
        "norm",
        1,
        "extended-exponent values scaled before squaring",
    ),
    (
        "src/tropo/zwd.rs",
        "norm",
        1,
        "RTKLIB geodist: squares summed from the last component to the first",
    ),
    (
        "tests/twobody_reference.rs",
        "norm",
        1,
        "reduces an angle, no vector norm",
    ),
];

/// The values that have a public constant, and its name.
const TIME_CONSTANTS: &[(f64, &str)] = &[
    (86_400.0, "SECONDS_PER_DAY, SECONDS_PER_DAY_I64"),
    (86_400.0e3, "SECONDS_PER_DAY_I64 * 1_000"),
    (86_400.0e6, "MICROSECONDS_PER_DAY_I64"),
    (86_400.0e9, "SECONDS_PER_DAY_I64 * 1_000_000_000"),
    (43_200.0, "J2000_NOON_OFFSET_S, SECONDS_PER_DAY / 2.0"),
    (604_800.0, "SECONDS_PER_WEEK, SECONDS_PER_WEEK_I64"),
    (302_400.0, "HALF_WEEK_S"),
    (32.184, "TT_MINUS_TAI_S"),
    (604_800.0e3, "SECONDS_PER_WEEK_I64 * 1_000"),
    (36_525.0, "DAYS_PER_JULIAN_CENTURY"),
    (2_451_545.0, "J2000_JD, J2000_JULIAN_DAY_NUMBER"),
    (2_451_544.5, "J2000_MIDNIGHT_JD"),
    (51_544.0, "J2000_MJD"),
    (51_544.5, "J2000_JD - MJD_JD_OFFSET"),
    (2_400_000.5, "MJD_JD_OFFSET"),
    (2_400_001.0, "MJD_EPOCH_JDN"),
    (2_444_244.5, "GPS_EPOCH_JD"),
    (2_444_245.0, "GPS_EPOCH_JDN"),
    (44_244.0, "GPS_EPOCH_MJD"),
    (
        630_763_200.0,
        "GPS_EPOCH_TO_J2000_S, GPS_EPOCH_TO_J2000_WHOLE_S",
    ),
    (2_453_736.5, "BDT_EPOCH_JD"),
    (2_453_737.0, "BDT_EPOCH_JDN"),
    (53_736.0, "BDT_EPOCH_MJD"),
    (189_345_600.0, "J2000_TO_BDT_EPOCH_WHOLE_S"),
    (2_440_587.5, "UNIX_EPOCH_JD"),
    (2_440_588.0, "UNIX_EPOCH_JDN"),
    (40_587.0, "UNIX_EPOCH_MJD"),
    (946_728_000.0, "J2000_UNIX_SECONDS"),
    (946_728_000.0e6, "J2000_UNIX_SECONDS * 1_000_000"),
];

/// Numbers that stay: the file, the value, how many there are, and why the
/// constant is not used.
const KEPT_NUMBERS: &[(&str, f64, usize, &str)] = &[
    (
        "src/astro/constants.rs",
        86_400.0,
        2,
        "defines the constant",
    ),
    (
        "src/astro/constants.rs",
        604_800.0,
        2,
        "defines the constant",
    ),
    (
        "src/astro/constants.rs",
        2_451_545.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/constants.rs",
        36_525.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/civil.rs",
        2_400_000.5,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/civil.rs",
        2_451_545.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/civil.rs",
        2_451_544.5,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/civil.rs",
        2_400_001.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/convert.rs",
        2_440_587.5,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/convert.rs",
        40_587.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/convert.rs",
        2_440_588.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/convert.rs",
        946_728_000.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/convert.rs",
        2_453_736.5,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/convert.rs",
        53_736.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/convert.rs",
        2_453_737.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/gps_coord.rs",
        2_444_244.5,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/gps_coord.rs",
        44_244.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/gps_coord.rs",
        2_444_245.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/time/gps_coord.rs",
        630_763_200.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/data/iers.rs",
        43_200.0,
        1,
        "a day of the published table",
    ),
    (
        "src/astro/data/iers.rs",
        44_244.0,
        1,
        "a day of the published table",
    ),
    (
        "src/astro/data/iers.rs",
        51_544.0,
        1,
        "a day of the published table",
    ),
    (
        "src/astro/data/iers.rs",
        53_736.0,
        1,
        "a day of the published table",
    ),
    (
        "src/astro/time/scales.rs",
        53_736.0,
        1,
        "a day of the leap-second table",
    ),
    (
        "src/astro/integrators/dp853_tableau.rs",
        51_544.0,
        2,
        "a coefficient that has the same value",
    ),
    (
        "src/astro/sgp4/vallado.rs",
        2_451_545.0,
        1,
        "the text of the published routine",
    ),
    (
        "src/astro/sgp4/vallado.rs",
        36_525.0,
        1,
        "the text of the published routine",
    ),
    ("src/astro/constants.rs", 32.184, 1, "defines the constant"),
    (
        "src/astro/time/civil.rs",
        43_200.0,
        1,
        "defines the constant",
    ),
    (
        "src/astro/passes.rs",
        43_200.0,
        1,
        "an orbital period that divides two sampling rates, not half a day",
    ),
    (
        "src/spp/atmosphere_certificate.rs",
        43_200.0,
        1,
        "a separate model of the solver, which shares nothing with what it checks",
    ),
    (
        "src/spp/centre_certificate.rs",
        43_200.0,
        1,
        "a separate model of the solver, which shares nothing with what it checks",
    ),
    ("src/sp3/combine.rs", 86_400.0, 1, "exact ticks in `i128`"),
    ("src/sp3/combine.rs", 51_544.0, 1, "exact ticks in `i128`"),
    (
        "src/spp/atmosphere_certificate.rs",
        86_400.0,
        3,
        "a separate model of the solver, which shares nothing with what it checks",
    ),
    (
        "src/spp/broadcast_certificate.rs",
        604_800.0,
        1,
        "a separate model of the solver, which shares nothing with what it checks",
    ),
    (
        "src/spp/broadcast_certificate.rs",
        630_763_200.0,
        1,
        "a separate model of the solver, which shares nothing with what it checks",
    ),
    (
        "src/spp/centre_certificate.rs",
        86_400.0,
        5,
        "a separate model of the solver, which shares nothing with what it checks",
    ),
];

fn rust_files(root: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(root).expect("read source directory") {
        let path = entry.expect("read source entry").path();
        if path.is_dir() {
            rust_files(&path, files);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        }
    }
}

fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .expect("path under the crate root")
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// Whether the function whose name is at `name` has a body, as opposed to a
/// trait function that only declares its signature.
fn has_body(tokens: &[Lexed], name: usize) -> bool {
    let mut i = name + 1;
    while let Some(lexed) = tokens.get(i) {
        match lexed.token {
            Token::Punct('{') => return true,
            Token::Punct(';') => return false,
            Token::Punct('(' | '[') => i = group_end(tokens, i),
            _ => {}
        }
        i += 1;
    }
    false
}

/// Whether the `let`, `const` or `static` name at `name` is bound to a closure,
/// or to a reference to one.
fn binds_closure(tokens: &[Lexed], name: usize) -> bool {
    let binding = tokens[..name]
        .iter()
        .rev()
        .find(|lexed| !is_ident(lexed, "mut"))
        .is_some_and(|lexed| {
            ["let", "const", "static"]
                .iter()
                .any(|k| is_ident(lexed, k))
        });
    if !binding {
        return false;
    }
    let mut i = name + 1;
    while let Some(lexed) = tokens.get(i) {
        match lexed.token {
            Token::Punct('=') => break,
            Token::Punct(';' | '{') => return false,
            Token::Punct('(' | '[') => i = group_end(tokens, i),
            _ => {}
        }
        i += 1;
    }
    tokens[(i + 1).min(tokens.len())..]
        .iter()
        .find(|lexed| lexed.token != Token::Punct('&') && !is_ident(lexed, "move"))
        .is_some_and(|lexed| lexed.token == Token::Punct('|'))
}

/// The line and the name of every definition named in `NAMES` in `source`.
fn definitions(source: &str) -> Vec<(usize, &'static str)> {
    let tokens = lex(source);
    let mut found = Vec::new();
    for (i, lexed) in tokens.iter().enumerate().skip(1) {
        let Some(&name) = NAMES.iter().find(|name| is_ident(lexed, name)) else {
            continue;
        };
        let function = is_ident(&tokens[i - 1], "fn") && has_body(&tokens, i);
        if function || binds_closure(&tokens, i) {
            found.push((lexed.line, name));
        }
    }
    found
}

#[test]
fn shared_helpers_have_no_private_copies() {
    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_files(&crate_root.join("src"), &mut files);
    rust_files(&crate_root.join("tests"), &mut files);

    // The lines of the definitions in the source, and their number in `KEPT`, by
    // file and name.
    let mut counts: BTreeMap<(String, &str), (Vec<usize>, usize)> = BTreeMap::new();
    for path in files {
        let file = relative(&crate_root, &path);
        if SKIPPED.contains(&file.as_str()) {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read Rust source");
        for (line, name) in definitions(&source) {
            let entry = counts.entry((file.clone(), name)).or_default();
            entry.0.push(line);
        }
    }
    for &(file, name, count, _) in KEPT {
        let entry = counts.entry((file.to_string(), name)).or_default();
        assert_eq!(entry.1, 0, "{file}: {name} is listed twice in KEPT");
        entry.1 = count;
    }

    let different: Vec<String> = counts
        .iter()
        .filter(|(_, (lines, kept))| lines.len() != *kept)
        .map(|((file, name), (lines, kept))| {
            format!("{file}: {name}: lines {lines:?}, KEPT has {kept}")
        })
        .collect();
    assert!(
        different.is_empty(),
        "private copies of shared helpers differ from KEPT. For a new one call \
         validate::finite or astro::math::vec3, or add a KEPT entry that states what \
         the shared function would change:\n{}",
        different.join("\n"),
    );
}

/// Whether the attribute whose `#` is at `hash` limits an item to tests.
fn test_attribute(tokens: &[Lexed], hash: usize) -> bool {
    let end = group_end(tokens, hash + 1);
    let words: Vec<&str> = tokens[(hash + 1).min(end)..end]
        .iter()
        .filter_map(|lexed| match &lexed.token {
            Token::Ident(word) => Some(word.as_str()),
            _ => None,
        })
        .collect();
    matches!(
        words.as_slice(),
        ["test"] | ["cfg", "test"] | ["cfg", "all", "test", ..]
    )
}

/// The value of a number token, whatever its base.
fn number_value(text: &str) -> Option<f64> {
    let digits = text.replace('_', "");
    let whole = |digits: &str| digits.find(['i', 'u']).unwrap_or(digits.len());
    for (prefix, base) in [("0x", 16), ("0o", 8), ("0b", 2)] {
        if let Some(digits) = digits.strip_prefix(prefix) {
            return u128::from_str_radix(&digits[..whole(digits)], base)
                .ok()
                .map(|value| value as f64);
        }
    }
    ["f32", "f64"]
        .iter()
        .find_map(|suffix| digits.strip_suffix(suffix))
        .unwrap_or(&digits[..whole(&digits)])
        .parse()
        .ok()
}

/// The numbers of the product `a * b * ...` that starts at `start`, empty where
/// there is no number.
fn factors(tokens: &[Lexed], start: usize) -> Vec<(usize, f64)> {
    let mut values = Vec::new();
    let mut i = start;
    while let Some(Lexed {
        token: Token::Number(text),
        line,
    }) = tokens.get(i)
    {
        values.push((*line, number_value(text).unwrap_or(f64::NAN)));
        if tokens.get(i + 1).map(|lexed| &lexed.token) != Some(&Token::Punct('*')) {
            break;
        }
        i += 2;
    }
    values
}

/// The line and the value of every number of [`TIME_CONSTANTS`] in `source`,
/// outside its tests: written out, or as a product of numbers.
fn time_numbers(source: &str) -> Vec<(usize, f64)> {
    let tokens = lex(source);
    let mut found = Vec::new();
    let mut i = 0;
    while let Some(lexed) = tokens.get(i) {
        if lexed.token == Token::Punct('#') && test_attribute(&tokens, i) {
            let mut start = group_end(&tokens, i + 1) + 1;
            while tokens.get(start).map(|lexed| &lexed.token) == Some(&Token::Punct('#')) {
                start = group_end(&tokens, start + 1) + 1;
            }
            i = item_end(&tokens, start);
            continue;
        }
        let mut values = factors(&tokens, i);
        // In `x / 24.0 * 3600.0` the first number divides.
        if i > 0 && matches!(tokens[i - 1].token, Token::Punct('/' | '%')) {
            values.truncate(1);
        }
        // The longest product that is a constant, else the next number.
        let known = (1..=values.len()).rev().find_map(|count| {
            let product: f64 = values[..count].iter().map(|(_, value)| value).product();
            TIME_CONSTANTS
                .iter()
                .any(|(constant, _)| *constant == product)
                .then_some((count, product))
        });
        if let Some((count, value)) = known {
            found.push((values[0].0, value));
            i += 2 * count - 1;
        } else {
            i += 1;
        }
    }
    found
}

#[test]
fn time_constants_have_no_private_copies() {
    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_files(&crate_root.join("src"), &mut files);

    // By file and the bits of the value, as in the scan of the helpers.
    let mut counts: BTreeMap<(String, u64), (Vec<usize>, usize)> = BTreeMap::new();
    for path in files {
        let file = relative(&crate_root, &path);
        if file.ends_with("tests.rs") || file.contains("/tests/") {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read Rust source");
        for (line, value) in time_numbers(&source) {
            let entry = counts.entry((file.clone(), value.to_bits())).or_default();
            entry.0.push(line);
        }
    }
    for &(file, value, count, _) in KEPT_NUMBERS {
        let entry = counts
            .entry((file.to_string(), value.to_bits()))
            .or_default();
        assert_eq!(entry.1, 0, "{file}: {value} is listed twice");
        entry.1 = count;
    }

    let different: Vec<String> = counts
        .iter()
        .filter(|(_, (lines, kept))| lines.len() != *kept)
        .map(|((file, bits), (lines, kept))| {
            let value = f64::from_bits(*bits);
            let name = TIME_CONSTANTS
                .iter()
                .find(|(constant, _)| *constant == value)
                .map_or("no constant", |(_, name)| name);
            format!("{file}: {value} ({name}): lines {lines:?}, KEPT_NUMBERS has {kept}")
        })
        .collect();
    assert!(
        different.is_empty(),
        "copies of the time constants differ from KEPT_NUMBERS. For a new one use the \
         constant in brackets, or add an entry that states why it is not that constant:\n{}",
        different.join("\n"),
    );
}

#[test]
fn number_scan_reads_every_spelling_outside_tests() {
    let source = r##"
const DAY: f64 = 86_400.0;
const DAY_MS: u32 = 86400_000_u32;
fn f(x: f64) -> f64 { (x - 2451545.0) * 8.64e4 + 51544.5f64 }
fn g(day: i64) -> i64 { day * 86_400i64 - 2_400_001 }
// 86_400
const TEXT: &str = "86_400";
const OTHER: [f64; 4] = [86_401.0, 86_400.5, 0.864, 8.64e-4];
const MASK: u64 = 0x86400;
#[cfg(test)]
const LATER: i64 = 604_800;
#[cfg(all(test, feature = "x"))]
#[allow(unused)]
mod inner { fn h() -> i64 { 604_800 } }
#[test]
fn check() { assert_eq!(604_800, 1); }
#[derive(Debug)]
struct Last([u8; 604_800]);
"##;
    assert_eq!(
        time_numbers(source),
        [
            (2, 86_400.0),
            (3, 86_400_000.0),
            (4, 2_451_545.0),
            (4, 86_400.0),
            (4, 51_544.5),
            (5, 86_400.0),
            (5, 2_400_001.0),
            (18, 604_800.0),
        ]
    );
}

#[test]
fn number_scan_reads_other_bases_and_products() {
    let source = r##"
const A: u32 = 0x15180 + 0x1_5180_u32 + 0o250600 + 0b1_0101_0001_1000_0000u64;
const B: f64 = 24.0 * 3_600.0;
const C: i64 = 60 * 60 * 24 * 7;
fn f(x: f64) -> f64 { x * 24.0 * 60.0 * 60.0 }
fn g(x: f64) -> f64 { 365.25 * 24.0 * 3_600.0 * x }
fn h(x: f64) -> f64 { x / 24.0 * 3_600.0 + 24.0 * x * 3_600.0 }
fn k(x: f64) -> f64 { x / 86_400.0 * 2.0 + 32.184 }
const D: f64 = 12.0 * 3_600.0 + 0.5 * 604_800.0;
"##;
    assert_eq!(
        time_numbers(source),
        [
            (2, 86_400.0),
            (2, 86_400.0),
            (2, 86_400.0),
            (2, 86_400.0),
            (3, 86_400.0),
            (4, 604_800.0),
            (5, 86_400.0),
            (6, 86_400.0),
            (8, 86_400.0),
            (8, 32.184),
            (9, 43_200.0),
            (9, 302_400.0),
        ]
    );
}

#[test]
fn number_scan_skips_no_more_than_what_the_attribute_is_on() {
    for (source, line) in [
        (
            "struct A { #[cfg(test)] a: u8, b: u8 }\nconst X: f64 = 86_400.0;",
            2,
        ),
        (
            "struct A { b: u8, #[cfg(test)] pub a: u8 }\nconst X: f64 = 86_400.0;",
            2,
        ),
        (
            "struct A { #[cfg(test)] pub(crate) a: u8,\nb: [u8; 86_400] }",
            2,
        ),
        ("enum A { #[cfg(test)] B { c: u8 },\nD = 86_400 }", 2),
        ("enum A { #[cfg(test)] B(u8),\nD = 86_400 }", 2),
        (
            "fn f() { match x { #[cfg(test)] 1 => { 2 }\n_ => 86_400 } }",
            2,
        ),
        (
            "fn f() { match x { #[cfg(test)] 1 => 2,\n_ => 86_400 } }",
            2,
        ),
        (
            "fn f() { #[cfg(test)] let x = if a { 1 } else { 2 };\nh(86_400) }",
            2,
        ),
        ("fn f() { #[cfg(test)] { g() }\nh(86_400) }", 2),
        ("fn f() { #[cfg(test)] g();\nh(86_400) }", 2),
        (
            "#[cfg(test)] #[path = \"a.rs\"] mod a;\nconst X: u32 = 86_400;",
            2,
        ),
    ] {
        assert_eq!(time_numbers(source), [(line, 86_400.0)], "{source}");
    }
    for source in [
        "struct A { #[cfg(test)] a: [u8; 86_400] }",
        "enum A { #[cfg(test)] B = 86_400 }",
        "fn f() { #[cfg(test)] let x = if a { 1 } else { 86_400 }; }",
        "fn f() { match x { #[cfg(test)] 1 => { 86_400 } _ => 2 } }",
    ] {
        assert!(time_numbers(source).is_empty(), "{source}");
    }
}

fn names(source: &str) -> Vec<&'static str> {
    definitions(source)
        .into_iter()
        .map(|(_, name)| name)
        .collect()
}

#[test]
fn scan_finds_every_form_of_definition() {
    let source = r##"
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { 0.0 }
pub(crate) fn
    norm3(v: [f64; 3]) -> f64 { 0.0 }
fn validate_finite<E>(
    field: &'static str,
    value: f64,
) -> Result<(), E> where E: Clone { Ok(()) }
mod inner {
    mod deeper { fn cross<T: Real>(a: &[T; 3], b: &[T; 3]) -> [T; 3] { todo!() } }
}
impl Vector { fn norm(&self) -> f64 { fn v3_dot() {} 0.0 } }
trait Products { fn cross3(self, other: Self) -> [f64; 3] { todo!() } }
macro_rules! products { () => { fn dot3() {} }; }
fn f() {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0];
    let mut norm: Box<f64> = move |v| v;
    let cross: &dyn Fn([f64; 3]) -> f64 = &|v| v[0];
    let v3_norm =
        |v: [f64; 3]| v[0];
}
"##;
    assert_eq!(
        names(source),
        [
            "dot",
            "norm3",
            "validate_finite",
            "cross",
            "norm",
            "v3_dot",
            "cross3",
            "dot3",
            "dot",
            "norm",
            "cross",
            "v3_norm",
        ]
    );
}

#[test]
fn scan_skips_calls_comments_literals_and_longer_names() {
    let source = r##"
// fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {}
/* fn dot() {} */
const TEXT: &str = "fn dot() {}";
fn dot3_ref(a: &[f64; 3], b: &[f64; 3]) -> f64 { 0.0 }
fn undot(a: f64) -> f64 { a }
trait Real { fn dot(a: &[f64; 3], b: &[f64]) -> Self; }
use crate::astro::math::vec3::{cross3, norm3 as norm};
fn f() {
    let dot = dot3(a, b) | c;
    let norm = norm3(v);
    let cross = [0.0; 3];
    self.validate_finite(|v| v);
}
"##;
    assert!(names(source).is_empty());
}
