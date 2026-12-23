//! The astronomy layer stays below the GNSS layer.
//!
//! `src/astro` is the astrodynamics engine that the GNSS modules
//! (`orbit_scoring`, `ephemeris`, `observables`, `sp3`, `positioning` and the
//! rest) are built on, so no library code under `astro` may use them. Besides
//! itself, `astro` may use only the crate modules in [`LOWER_MODULES`]:
//! validation, the shared constants and tolerances, the WGS 84 frame types,
//! the text-format helpers and the satellite identifiers. Those modules are
//! held to the same rule, so nothing `astro` uses reaches the GNSS layer
//! either.
//!
//! The test reads each of these modules from its root file and follows its
//! `mod` declarations (`#[path]` included), so it reads the files compiled
//! into the library. A path leaves the allowed set when it starts with
//! `crate::`, `$crate::` or `sidereon_core::` (the crate's name for itself)
//! and its next segment, or a segment of a grouped import, is not in
//! [`LOWER_MODULES`]. A chain of `super::` that climbs to the crate root is
//! read the same way, and a glob of the crate root is refused, since it
//! brings in the GNSS re-exports of `lib.rs`. So is a new name for the crate
//! root (`use crate as root`), which would hide what is read through it.
//!
//! A GNSS-layer item with a public path under `astro` keeps it through one
//! `pub use` listed in [`KEPT_PUBLIC_PATHS`]. No other library code under
//! `astro` names that item.
//!
//! Comments, doc examples included, and string literals are not code. Items
//! and statements under a `cfg` that holds only for tests are not compiled
//! into the library, so they are not checked either: tests under `astro` may
//! still compare its results with the GNSS layer.

use std::fs;
use std::path::{Path, PathBuf};

#[path = "support/rust_tokens.rs"]
mod rust_tokens;

use rust_tokens::{group_end, is_ident, lex, Lexed, Token};

/// The crate modules `astro` is built on. Library code under `astro`, and
/// under each of these modules, may use these and no other crate module.
const LOWER_MODULES: &[&str] = &[
    "astro",
    "constants",
    "format",
    "frame",
    "id",
    "tolerances",
    "validate",
];

/// GNSS-layer items whose public path is under `astro`: the file of the
/// `pub use` that keeps the path, and the item it re-exports.
const KEPT_PUBLIC_PATHS: &[(&str, &str)] = &[(
    "astro/attitude/gnss/mod.rs",
    "crate::orbit_scoring::attitude::OrbitAttitudeTrajectory",
)];

/// Keywords that start an item, as opposed to a statement, field or arm.
const ITEM_KEYWORDS: &[&str] = &[
    "async",
    "const",
    "enum",
    "extern",
    "fn",
    "impl",
    "macro_rules",
    "mod",
    "pub",
    "static",
    "struct",
    "trait",
    "type",
    "union",
    "unsafe",
    "use",
];

/// A path that leaves [`LOWER_MODULES`].
#[derive(Debug)]
struct Escape {
    line: usize,
    path: String,
}

/// A `mod name;` declaration whose file is compiled into the library.
#[derive(Debug)]
struct ChildModule {
    /// The inline modules around the declaration, then its name.
    path: Vec<String>,
    /// The value of its `#[path]` attribute.
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Default)]
struct FileScan {
    escapes: Vec<Escape>,
    children: Vec<ChildModule>,
    /// The lines that name an item of [`KEPT_PUBLIC_PATHS`], with its name.
    kept_names: Vec<(usize, String)>,
}

/// A path that leaves [`LOWER_MODULES`], where it is.
#[derive(Debug)]
struct Found {
    file: PathBuf,
    line: usize,
    path: String,
    /// The source line, trimmed.
    text: String,
}

impl Found {
    fn location(&self) -> String {
        format!("{}:{}", self.file.display(), self.line)
    }
}

#[derive(Debug, Default)]
struct Walk {
    escapes: Vec<Found>,
    /// Where library code names an item of [`KEPT_PUBLIC_PATHS`], with its name.
    kept_names: Vec<(String, String)>,
    files: Vec<PathBuf>,
}

/// The last segment of a path.
fn item_name(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

/// The index of the bracket that closes the group `from` is in, or the end of
/// the file.
fn scope_end(tokens: &[Lexed], from: usize) -> usize {
    let mut depth = 0_usize;
    for (i, lexed) in tokens.iter().enumerate().skip(from) {
        match lexed.token {
            Token::Punct('(' | '[' | '{') => depth += 1,
            Token::Punct(')' | ']' | '}') => {
                if depth == 0 {
                    return i;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    tokens.len()
}

/// The index past the item or statement that starts at `start`. An item
/// (`mod`, `fn`, `use`, `impl`, ...) ends with its `;` or its braced body; a
/// statement, field, variant or match arm ends with its `;` or `,`. Neither
/// runs past the group it is in.
fn item_end(tokens: &[Lexed], start: usize) -> usize {
    let is_item = tokens.get(start).is_some_and(|lexed| {
        matches!(&lexed.token, Token::Ident(word) if ITEM_KEYWORDS.contains(&word.as_str()))
    });
    let mut depth = 0_usize;
    for (i, lexed) in tokens.iter().enumerate().skip(start) {
        match lexed.token {
            Token::Punct('(' | '[' | '{') => depth += 1,
            Token::Punct(close @ (')' | ']' | '}')) => {
                if depth == 0 {
                    return i;
                }
                depth -= 1;
                if depth == 0 && is_item && close == '}' {
                    return i + 1;
                }
            }
            Token::Punct(';') if depth == 0 => return i + 1,
            Token::Punct(',') if depth == 0 && !is_item => return i + 1,
            _ => {}
        }
    }
    tokens.len()
}

/// Split a parenthesized list at its top-level commas.
fn split_terms(tokens: &[Lexed]) -> Vec<&[Lexed]> {
    let mut terms = Vec::new();
    let mut depth = 0_i32;
    let mut start = 0;
    for (i, lexed) in tokens.iter().enumerate() {
        match lexed.token {
            Token::Punct('(' | '[' | '{') => depth += 1,
            Token::Punct(')' | ']' | '}') => depth -= 1,
            Token::Punct(',') if depth == 0 => {
                terms.push(&tokens[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < tokens.len() {
        terms.push(&tokens[start..]);
    }
    terms
}

/// Whether a `cfg` predicate holds only when compiling tests: `test`, an
/// `all` with a test-only term, or an `any` whose terms are all test-only.
fn predicate_is_test_only(predicate: &[Lexed]) -> bool {
    match predicate {
        [single] => is_ident(single, "test"),
        [operator, open, terms @ .., close]
            if open.token == Token::Punct('(') && close.token == Token::Punct(')') =>
        {
            let terms = split_terms(terms);
            if is_ident(operator, "all") {
                terms.iter().any(|term| predicate_is_test_only(term))
            } else if is_ident(operator, "any") {
                !terms.is_empty() && terms.iter().all(|term| predicate_is_test_only(term))
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Whether an attribute (the tokens inside `#[...]`) is a test-only `cfg`.
fn cfg_is_test_only(attribute: &[Lexed]) -> bool {
    match attribute {
        [name, open, predicate @ .., close]
            if is_ident(name, "cfg")
                && open.token == Token::Punct('(')
                && close.token == Token::Punct(')') =>
        {
            predicate_is_test_only(predicate)
        }
        _ => false,
    }
}

/// The file of a `#[path = "..."]` attribute.
fn path_value(attribute: &[Lexed]) -> Option<String> {
    match attribute {
        [name, equals, value] if is_ident(name, "path") && equals.token == Token::Punct('=') => {
            match &value.token {
                Token::Str(file) => Some(file.clone()),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The identifiers and `::` at the start of `tokens`, as written, without a
/// trailing `::`.
fn path_text(tokens: &[Lexed]) -> String {
    let mut text = String::new();
    for lexed in tokens {
        match &lexed.token {
            Token::Ident(word) => text.push_str(word),
            Token::PathSep => text.push_str("::"),
            _ => break,
        }
    }
    text.trim_end_matches("::").to_string()
}

/// Check the crate-level segment at `at` of a path whose prefix (`crate::`,
/// `super::super::`, ...) starts at `start`.
fn check_segment(tokens: &[Lexed], start: usize, at: usize, scan: &mut FileScan) {
    let prefix = path_text(&tokens[start..at]);
    let line = tokens[start].line;
    let mut escape = |segment: usize| {
        let allowed = matches!(
            &tokens[segment].token,
            Token::Ident(word) if LOWER_MODULES.contains(&word.as_str())
        );
        if !allowed {
            let rest = match tokens[segment].token {
                Token::Punct('*') => "*".to_string(),
                _ => path_text(&tokens[segment..]),
            };
            scan.escapes.push(Escape {
                line,
                path: format!("{prefix}::{rest}"),
            });
        }
    };
    match tokens.get(at).map(|lexed| &lexed.token) {
        Some(Token::Ident(_) | Token::Punct('*')) => escape(at),
        Some(Token::Punct('{')) => {
            let end = group_end(tokens, at);
            let mut depth = 0_usize;
            let mut entry_start = true;
            for (i, lexed) in tokens.iter().enumerate().take(end).skip(at + 1) {
                if entry_start
                    && depth == 0
                    && matches!(lexed.token, Token::Ident(_) | Token::Punct('*'))
                {
                    escape(i);
                }
                entry_start = false;
                match lexed.token {
                    Token::Punct('(' | '[' | '{') => depth += 1,
                    Token::Punct(')' | ']' | '}') => depth = depth.saturating_sub(1),
                    Token::Punct(',') if depth == 0 => entry_start = true,
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// Whether the `super` at `at` starts a path. `self::super` starts one too.
fn starts_path(tokens: &[Lexed], at: usize) -> bool {
    let after_separator = at > 0 && tokens[at - 1].token == Token::PathSep;
    !after_separator
        || at > 1
            && is_ident(&tokens[at - 2], "self")
            && (at == 2 || tokens[at - 3].token != Token::PathSep)
}

/// Follow the chain of `super::` at `at`, in a path that starts at `start` and
/// is still `depth` modules below the crate root, and check what follows the
/// `super` that reaches the root. The chain may go on inside a group, as in
/// `super::{super::sp3}`.
fn check_supers(tokens: &[Lexed], start: usize, at: usize, depth: usize, scan: &mut FileScan) {
    let mut next = at;
    let mut climbs = 0;
    while tokens
        .get(next)
        .is_some_and(|lexed| is_ident(lexed, "super"))
    {
        climbs += 1;
        next += 1;
        if tokens.get(next).map(|lexed| &lexed.token) != Some(&Token::PathSep) {
            // The path ends with this `super`. `use super::super as root` names
            // the crate root; `pub(super)` names nothing.
            let renamed = tokens.get(next).is_some_and(|next| is_ident(next, "as"));
            if renamed && climbs >= depth {
                scan.escapes.push(Escape {
                    line: tokens[start].line,
                    path: format!("{} as", path_text(&tokens[start..next])),
                });
            }
            return;
        }
        next += 1;
    }
    if climbs == 0 {
        return;
    }
    if climbs >= depth {
        check_segment(tokens, start, next, scan);
    } else if tokens.get(next).map(|lexed| &lexed.token) == Some(&Token::Punct('{')) {
        for i in next + 1..group_end(tokens, next) {
            let entry = matches!(tokens[i - 1].token, Token::Punct('{' | ','));
            // Longer chains than the rest of the way are found on their own.
            if entry && is_ident(&tokens[i], "super") && !reaches_root(tokens, i, depth) {
                check_supers(tokens, i, i, depth - climbs, scan);
            }
        }
    }
}

/// Whether the `super::` chain at `at` has at least `depth` links by itself.
fn reaches_root(tokens: &[Lexed], at: usize, depth: usize) -> bool {
    (0..depth).all(|link| {
        tokens
            .get(at + 2 * link)
            .is_some_and(|lexed| is_ident(lexed, "super"))
    })
}

/// Scan one source file of `module`, the module's path below the crate root.
fn scan_source(source: &str, module: &[String]) -> FileScan {
    let tokens = lex(source);
    let token = |i: usize| tokens.get(i).map(|lexed| &lexed.token);
    let mut scan = FileScan::default();
    // The inline `mod name { ... }` blocks around the current token, with the
    // bracket depth of each body.
    let mut inline: Vec<(String, usize)> = Vec::new();
    let mut depth = 0_usize;
    let mut test_only = false;
    let mut path_attribute = None;
    let mut i = 0;
    while i < tokens.len() {
        let line = tokens[i].line;
        match &tokens[i].token {
            Token::Punct('#') => {
                let inner = token(i + 1) == Some(&Token::Punct('!'));
                let open = i + 1 + usize::from(inner);
                if token(open) == Some(&Token::Punct('[')) {
                    let close = group_end(&tokens, open);
                    let attribute = &tokens[open + 1..close.max(open + 1)];
                    if cfg_is_test_only(attribute) {
                        if inner {
                            // `#![cfg(test)]`: the rest of this module is test-only.
                            i = scope_end(&tokens, close + 1);
                            continue;
                        }
                        test_only = true;
                    }
                    if let Some(file) = path_value(attribute) {
                        path_attribute = Some(file);
                    }
                    i = close + 1;
                    continue;
                }
            }
            _ if test_only => {
                i = item_end(&tokens, i);
                test_only = false;
                path_attribute = None;
                continue;
            }
            Token::Ident(word) if word == "mod" => {
                if let Some(Token::Ident(name)) = token(i + 1) {
                    match token(i + 2) {
                        Some(Token::Punct(';')) => {
                            let mut path: Vec<String> =
                                inline.iter().map(|(name, _)| name.clone()).collect();
                            path.push(name.clone());
                            scan.children.push(ChildModule {
                                path,
                                file: path_attribute.take(),
                                line,
                            });
                            i += 3;
                            continue;
                        }
                        Some(Token::Punct('{')) => {
                            depth += 1;
                            inline.push((name.clone(), depth));
                            path_attribute = None;
                            i += 3;
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            Token::Ident(word)
                if (word == "crate" || word == "sidereon_core")
                    && token(i + 1) == Some(&Token::PathSep) =>
            {
                check_segment(&tokens, i, i + 2, &mut scan);
            }
            Token::Ident(word)
                if (word == "crate" || word == "sidereon_core")
                    && tokens.get(i + 1).is_some_and(|next| is_ident(next, "as")) =>
            {
                scan.escapes.push(Escape {
                    line,
                    path: format!("{word} as"),
                });
            }
            Token::Ident(word) if word == "super" && starts_path(&tokens, i) => {
                check_supers(&tokens, i, i, module.len() + inline.len(), &mut scan);
            }
            Token::Ident(word)
                if KEPT_PUBLIC_PATHS
                    .iter()
                    .any(|(_, path)| item_name(path) == word) =>
            {
                scan.kept_names.push((line, word.clone()));
            }
            Token::Punct('(' | '[' | '{') => depth += 1,
            Token::Punct(')' | ']' | '}') => {
                depth = depth.saturating_sub(1);
                if inline.last().is_some_and(|(_, body)| *body > depth) {
                    inline.pop();
                }
            }
            Token::Punct(';') => path_attribute = None,
            _ => {}
        }
        i += 1;
    }
    scan
}

/// Scan `file`, a file of `module`, and the files of its child modules.
fn walk_module(file: &Path, module: &[String], walk: &mut Walk) {
    let source =
        fs::read_to_string(file).unwrap_or_else(|error| panic!("read {}: {error}", file.display()));
    let scan = scan_source(&source, module);
    walk.files.push(file.to_path_buf());
    let lines: Vec<&str> = source.lines().collect();
    for escape in scan.escapes {
        walk.escapes.push(Found {
            file: file.to_path_buf(),
            line: escape.line,
            path: escape.path,
            text: lines
                .get(escape.line - 1)
                .map_or("", |text| text.trim())
                .to_string(),
        });
    }
    for (line, name) in scan.kept_names {
        walk.kept_names
            .push((name, format!("{}:{line}", file.display())));
    }
    let directory = file.parent().expect("source directory");
    let children_directory = if file.file_name().is_some_and(|name| name == "mod.rs") {
        directory.to_path_buf()
    } else {
        directory.join(file.file_stem().expect("source file stem"))
    };
    for child in scan.children {
        let (inline, name) = child.path.split_at(child.path.len() - 1);
        let base = inline
            .iter()
            .fold(children_directory.clone(), |base, name| base.join(name));
        let child_file = match child.file {
            Some(path) if inline.is_empty() => directory.join(path),
            Some(path) => base.join(path),
            None => {
                let flat = base.join(format!("{}.rs", name[0]));
                if flat.is_file() {
                    flat
                } else {
                    base.join(&name[0]).join("mod.rs")
                }
            }
        };
        assert!(
            child_file.is_file(),
            "{}:{}: no file {} for module {}",
            file.display(),
            child.line,
            child_file.display(),
            child.path.join("::"),
        );
        let mut child_module = module.to_vec();
        child_module.extend(child.path);
        walk_module(&child_file, &child_module, walk);
    }
}

#[test]
fn astro_and_its_lower_modules_use_nothing_above_them() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut walk = Walk::default();
    for name in LOWER_MODULES {
        let flat = source.join(format!("{name}.rs"));
        let root = if flat.is_file() {
            flat
        } else {
            source.join(name).join("mod.rs")
        };
        walk_module(&root, &[(*name).to_string()], &mut walk);
    }
    // The walk follows nested and `#[path]` module declarations.
    for file in [
        "astro/attitude/gnss/block.rs",
        "astro/math/fast_math/power_tables.rs",
        "format/kvn.rs",
    ] {
        assert!(
            walk.files.iter().any(|scanned| scanned.ends_with(file)),
            "{file} is not scanned"
        );
    }

    let mut kept = vec![0; KEPT_PUBLIC_PATHS.len()];
    let escapes: Vec<String> = walk
        .escapes
        .iter()
        .filter(|found| {
            let position = KEPT_PUBLIC_PATHS.iter().position(|(file, path)| {
                found.file.ends_with(file)
                    && found.path == *path
                    && found.text.starts_with("pub use ")
            });
            if let Some(index) = position {
                kept[index] += 1;
            }
            position.is_none()
        })
        .map(|found| format!("{}: {}", found.location(), found.path))
        .collect();
    assert!(
        escapes.is_empty(),
        "library code under `astro` or a module it is built on uses a crate module \
         outside {LOWER_MODULES:?}. Move what it needs into `astro` or a module below \
         both, or move the caller up into the GNSS layer:\n{}",
        escapes.join("\n")
    );

    for ((file, path), count) in KEPT_PUBLIC_PATHS.iter().zip(kept) {
        assert_eq!(count, 1, "{file} re-exports `{path}` once");
        let name = item_name(path);
        let named: Vec<&str> = walk
            .kept_names
            .iter()
            .filter(|(kept, _)| kept == name)
            .map(|(_, location)| location.as_str())
            .collect();
        assert_eq!(
            named.len(),
            1,
            "library code under `astro` names `{name}` besides its re-export: {named:?}"
        );
    }
}

fn escapes(source: &str, module: &[&str]) -> Vec<String> {
    let module: Vec<String> = module.iter().map(|name| (*name).to_string()).collect();
    scan_source(source, &module)
        .escapes
        .into_iter()
        .map(|escape| escape.path)
        .collect()
}

#[test]
fn scan_finds_paths_that_leave_the_lower_modules() {
    assert_eq!(
        escapes(
            "use crate::orbit_scoring::{qsw_rotation, qsw_reference_rotation};",
            &["astro", "qsw"]
        ),
        ["crate::orbit_scoring"]
    );
    assert_eq!(
        escapes(
            "use crate::{astro::math::wide::Wide, ephemeris::{BroadcastEphemeris, Sp3}, *};",
            &["astro", "attitude", "gnss", "orbit"]
        ),
        ["crate::ephemeris", "crate::*"]
    );
    assert_eq!(
        escapes(
            "fn f() { let _ = sidereon_core::observables::ObservableEphemerisSource::f; }",
            &["astro"]
        ),
        ["sidereon_core::observables::ObservableEphemerisSource::f"]
    );
    assert_eq!(
        escapes("use super::super::sp3::Sp3;", &["astro", "time"]),
        ["super::super::sp3::Sp3"]
    );
    assert!(escapes("use super::super::sp3::Sp3;", &["astro", "time", "civil"]).is_empty());
    assert_eq!(escapes("use super::*;", &["astro"]), ["super::*"]);
    assert_eq!(
        escapes(
            "macro_rules! m { () => { $crate::sp3::Sp3::parse(b\"\") }; }",
            &["astro"]
        ),
        ["crate::sp3::Sp3::parse"]
    );
    // The chain may start with `self::` and go on inside a group, and the crate
    // root may be renamed.
    assert_eq!(
        escapes("use self::super::super::sp3::Sp3;", &["astro", "time"]),
        ["super::super::sp3::Sp3"]
    );
    assert_eq!(
        escapes(
            "use super::{scales::Scale, super::{math::wide, sp3::Sp3}};",
            &["astro", "time"]
        ),
        ["super::math::wide", "super::sp3::Sp3"]
    );
    assert_eq!(
        escapes(
            "use crate as root; use super::super as top; pub(super) fn f() {}",
            &["astro", "time"]
        ),
        ["crate as", "super::super as"]
    );
    // Inline modules deepen `super::` chains until they close.
    assert_eq!(
        escapes(
            "mod inner { use super::super::ephemeris::Sp3; }\nuse super::constants::C_M_S;",
            &["astro"]
        ),
        ["super::super::ephemeris::Sp3"]
    );
}

#[test]
fn scan_skips_comments_literals_and_test_only_code() {
    let source = r##"
/// [`crate::orbit_scoring::rtn_components`]
// crate::sp3::Sp3
/* crate::sp3 /* nested */ crate::sp3 */
const LABEL: &str = "crate::sp3::Sp3 \" crate::sp3";
const RAW: &str = r#"crate::sp3 " crate::sp3"#;
fn f<'a>(x: &'a str) -> [char; 2] { let _ = x; ['"', '\''] }
use crate::validate::finite;
fn g() {
    #[cfg(all(test, sidereon_repo_tests))]
    crate::orbit_determination::record(1, 2);
    crate::bias::civil_datetime_instant();
}
#[cfg(test)]
mod tests {
    use crate::sp3::Sp3;
}
#[cfg(any(feature = "orbit-scoring-fuzz", test))]
pub use crate::orbit_scoring::rtn_length_check_applies;
"##;
    assert_eq!(
        escapes(source, &["astro", "qsw"]),
        [
            "crate::bias::civil_datetime_instant",
            "crate::orbit_scoring::rtn_length_check_applies",
        ]
    );
}

#[test]
fn scan_lists_library_child_modules() {
    let source = r#"
mod a;
#[cfg(test)]
mod tests;
#[cfg(test)]
#[path = "b_tests.rs"]
mod b_tests;
#[path = "c/d.rs"]
pub(crate) mod d;
pub mod e {
    pub mod f;
}
"#;
    let children: Vec<(String, Option<String>)> = scan_source(source, &["astro".to_string()])
        .children
        .into_iter()
        .map(|child| (child.path.join("::"), child.file))
        .collect();
    assert_eq!(
        children,
        [
            ("a".to_string(), None),
            ("d".to_string(), Some("c/d.rs".to_string())),
            ("e::f".to_string(), None),
        ]
    );
}

#[test]
fn scan_finds_library_code_that_names_a_kept_item() {
    let source = r#"
pub use crate::orbit_scoring::attitude::OrbitAttitudeTrajectory;
/// [`OrbitAttitudeTrajectory`]
fn f(_: &OrbitAttitudeTrajectory<'_>) {}
#[cfg(test)]
mod tests {
    use super::OrbitAttitudeTrajectory;
}
"#;
    let module = ["astro".to_string(), "attitude".to_string()];
    let lines: Vec<usize> = scan_source(source, &module)
        .kept_names
        .into_iter()
        .map(|(line, _)| line)
        .collect();
    assert_eq!(lines, [2, 4]);
}
