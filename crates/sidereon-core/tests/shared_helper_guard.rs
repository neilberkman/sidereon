//! Source guard for private copies of the shared finite check and 3-vector
//! products.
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

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "support/rust_tokens.rs"]
mod rust_tokens;

use rust_tokens::{group_end, is_ident, lex, Lexed, Token};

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
