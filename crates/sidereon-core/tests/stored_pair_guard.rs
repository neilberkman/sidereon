//! Source guard for reads of the pair an `Instant` stores.
//!
//! The pair of a split Julian date is a day and a fraction to add only when it
//! holds no `:60` label: a label is stored as a pair whose sum is another
//! second. `Instant::stated` reads the pair with its time scale and gives a
//! label, a plain split or a nanosecond count. This test scans the crate's
//! source for what reads the pair without it, counts those places for each
//! file, and fails where the counts differ from [`KEPT`].
//!
//! A read is a call of `julian_date()`, the field `repr`, `InstantRepr::JulianDate`
//! with or without its path, `Self::JulianDate`, or a second name for
//! `InstantRepr`, wherever it stands: in a pattern, in `matches!` or as a
//! constructor, which the scan does not tell apart. A line counts once. Test
//! modules, test files, comments and string literals do not count.
//!
//! The scan does not see what a function does with a bare `JulianDateSplit`, and it
//! keeps a count for each file, not which line the read is on.
//!
//! A new entry states why the pair at that place cannot be a label, or how the
//! code reads one.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "support/rust_tokens.rs"]
mod rust_tokens;

use rust_tokens::{group_end, is_ident, lex, Lexed, Token};

/// The places that stay: the file, how many there are, and why they stay.
const KEPT: &[(&str, usize, &str)] = &[
    (
        "astro/passes.rs",
        1,
        "a nanosecond count, after the label is refused",
    ),
    (
        "astro/time/ccsds.rs",
        2,
        "the CUC counters, which refuse UTC and GLONASST",
    ),
    (
        "astro/time/civil.rs",
        2,
        "Instant::stated, the label reader itself",
    ),
    (
        "astro/time/convert.rs",
        26,
        "the time conversions: each reads a label or refuses it before it adds the pair",
    ),
    (
        "astro/time/model.rs",
        4,
        "Instant::from_julian_date and Instant::julian_date",
    ),
    (
        "ionex/mod.rs",
        3,
        "the range of an instant on the civil clock, which holds no label",
    ),
    (
        "rinex_clock/epoch.rs",
        17,
        "the clock reader's own pairs, compared by bits and written back; a label is \
         recognized in both forms",
    ),
    ("sp3/continuity.rs", 2, "the bits of an epoch as a key"),
    ("sp3/mod.rs", 1, "the parser's constructor"),
    (
        "sp3/rtklib.rs",
        4,
        "record_form of the pair, then the boundary the label precedes",
    ),
    (
        "sp3/write.rs",
        8,
        "record_form of the pair in the writer; the exact epoch axis takes the record form",
    ),
    (
        "tropo/mod.rs",
        3,
        "the range of an instant on the civil clock, which holds no label",
    ),
    (
        "tropo/vmf.rs",
        2,
        "an instant on the civil clock, which holds no label",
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

fn is_punct(tokens: &[Lexed], i: usize, c: char) -> bool {
    tokens
        .get(i)
        .is_some_and(|lexed| lexed.token == Token::Punct(c))
}

fn ident_at(tokens: &[Lexed], i: usize, word: &str) -> bool {
    tokens.get(i).is_some_and(|lexed| is_ident(lexed, word))
}

/// The index past the item at `i` that is built for tests only, or `None` where none starts.
fn past_test_item(tokens: &[Lexed], i: usize) -> Option<usize> {
    let attribute =
        is_punct(tokens, i, '#') && is_punct(tokens, i + 1, '[') && ident_at(tokens, i + 2, "cfg");
    if !attribute {
        return None;
    }
    let end = group_end(tokens, i + 1);
    let condition = &tokens[i + 2..end];
    let has = |word| condition.iter().any(|lexed| is_ident(lexed, word));
    if !has("test") || has("not") || has("any") {
        return None;
    }
    let mut i = end + 1;
    while let Some(lexed) = tokens.get(i) {
        match lexed.token {
            Token::Punct('{') => return Some(group_end(tokens, i) + 1),
            Token::Punct(';') => return Some(i + 1),
            Token::Punct('(' | '[') => i = group_end(tokens, i),
            _ => {}
        }
        i += 1;
    }
    Some(i)
}

/// Whether the path that ends at `i` is what a `type` item stands for.
fn named_by_type(tokens: &[Lexed], mut i: usize) -> bool {
    while i >= 2 && tokens[i - 1].token == Token::PathSep {
        i -= 2;
    }
    i >= 3 && is_punct(tokens, i - 1, '=') && ident_at(tokens, i - 3, "type")
}

/// The lines that read a stored pair.
fn reads(source: &str) -> Vec<usize> {
    let tokens = lex(source);
    // SGP4 has a tuple struct of the same name.
    let sgp4_name = |i: usize| {
        i < 2
            || tokens[i - 1].token != Token::PathSep
            || !(ident_at(&tokens, i - 2, "InstantRepr") || ident_at(&tokens, i - 2, "Self"))
    };
    let imports_variants = (2..tokens.len()).any(|i| {
        ident_at(&tokens, i - 2, "InstantRepr")
            && tokens[i - 1].token == Token::PathSep
            && (is_punct(&tokens, i, '*') || is_punct(&tokens, i, '{'))
    });
    let mut found = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if let Some(end) = past_test_item(&tokens, i) {
            i = end;
            continue;
        }
        let variant = ident_at(&tokens, i, "JulianDate") && (imports_variants || !sgp4_name(i));
        let method = ident_at(&tokens, i, "julian_date")
            && i > 0
            && (is_punct(&tokens, i - 1, '.') || tokens[i - 1].token == Token::PathSep);
        // The field itself: `instant.repr`, or named in a pattern or a constructor.
        let field = ident_at(&tokens, i, "repr")
            && i > 0
            && (is_punct(&tokens, i - 1, '.')
                || ((is_punct(&tokens, i - 1, '{') || is_punct(&tokens, i - 1, ','))
                    && [',', '}', ':'].iter().any(|&c| is_punct(&tokens, i + 1, c))));
        // Another name for the enum: `InstantRepr as R` or `type R = InstantRepr`.
        let renamed = ident_at(&tokens, i, "InstantRepr")
            && (ident_at(&tokens, i + 1, "as") || (i > 0 && named_by_type(&tokens, i)));
        if (variant || method || field || renamed) && found.last() != Some(&tokens[i].line) {
            found.push(tokens[i].line);
        }
        i += 1;
    }
    found
}

#[test]
fn stored_pairs_are_read_through_the_label_reader() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&root, &mut files);
    let sources: Vec<(PathBuf, String)> = files
        .into_iter()
        .map(|path| {
            let source = fs::read_to_string(&path).expect("read Rust source");
            (path, source)
        })
        .collect();

    let mut counts: BTreeMap<String, (Vec<usize>, usize)> = BTreeMap::new();
    for (path, source) in &sources {
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .expect("UTF-8 file name");
        if stem == "tests" || stem.ends_with("_tests") {
            continue;
        }
        let lines = reads(source);
        if !lines.is_empty() {
            let file = path
                .strip_prefix(&root)
                .expect("path under the source root")
                .components()
                .map(|component| component.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            counts.entry(file).or_default().0 = lines;
        }
    }
    for &(file, count, _) in KEPT {
        let entry = counts.entry(file.to_string()).or_default();
        assert_eq!(entry.1, 0, "{file} is listed twice in KEPT");
        entry.1 = count;
    }

    let different: Vec<String> = counts
        .iter()
        .filter(|(_, (lines, kept))| lines.len() != *kept)
        .map(|(file, (lines, kept))| format!("{file}: lines {lines:?}, KEPT has {kept}"))
        .collect();
    assert!(
        different.is_empty(),
        "reads of the stored pair of an Instant differ from KEPT. Read the instant with \
         Instant::stated, or add a KEPT entry that states how the code reads a :60 \
         label:\n{}",
        different.join("\n"),
    );
}

#[test]
fn scan_finds_every_form_of_read() {
    let source = r##"
fn a(i: Instant) { if let InstantRepr::JulianDate(split) = i.repr {} }
fn b(i: Instant) { match i.repr { model::InstantRepr::JulianDate(_) => {} _ => {} } }
fn c(i: Instant) { i.julian_date().map(sum); }
fn d(i: Option<Instant>) { i.as_ref().and_then(Instant::julian_date); }
#[cfg(all(test, extra))]
mod tests { fn e(i: Instant) { i.julian_date(); } }
#[cfg(not(test))]
fn g(i: Instant) { i.julian_date(); }
fn f(i: Instant) { matches!(i.repr, InstantRepr::JulianDate(_)); }
"##;
    assert_eq!(reads(source), [2, 3, 4, 5, 9, 10]);
    let imported = "use model::InstantRepr::*; fn a() { if let JulianDate(x) = i.repr {} }";
    assert_eq!(reads(imported).len(), 1);
    let renamed = r##"
use model::InstantRepr as Repr;
type R = model::InstantRepr;
type S = InstantRepr;
fn a(i: Instant) {
    match i.repr {
        InstantRepr::Nanos(n) => {}
        other => helper(other),
    }
}
fn b(i: Instant) { let Instant { scale, repr } = i; }
fn c(i: Instant) { let Instant { repr: kept, .. } = i; }
impl InstantRepr {
    fn d(&self) {
        if let Self::JulianDate(split) = self {}
    }
}
"##;
    assert_eq!(reads(renamed), [2, 3, 4, 6, 11, 12, 15]);
}

#[test]
fn scan_skips_other_names_comments_and_literals() {
    let source = r##"
#[repr(u8)]
enum E { A }
fn b(repr: InstantRepr) { let x: InstantRepr = y; }
// i.julian_date()
const TEXT: &str = "InstantRepr::JulianDate(split)";
fn julian_date(&self) -> Option<JulianDateSplit> { None }
fn a(i: Instant) { i.stated(); let jd = JulianDate(whole, fraction); jd.julian_dates(); }
"##;
    assert!(reads(source).is_empty());
}
