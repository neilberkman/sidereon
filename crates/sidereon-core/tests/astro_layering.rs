//! Dependencies of the library, including inline modules and feature-gated code.
//! Only test-only items are outside the table. Astronomy and the small set of
//! modules it uses also stay independent of the GNSS parts of the base.
//! Source paths cannot reveal implicit use of a trait implementation in a higher layer.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

#[path = "support/rust_tokens.rs"]
mod rust_tokens;

use rust_tokens::{group_end, is_ident, item_end, lex, Lexed, Token};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layer {
    Base,
    Orbits,
    Formats,
    Positioning,
    Rest,
}
use Layer::*;

impl Layer {
    fn permits(self, target: Self) -> bool {
        self == target
            || target == Base
            || self == Rest
            || (self == Positioning && target == Formats)
    }
}

// Each row lists direct children only. The crate root holds the complete API.
const MODULES: &[(Layer, &str, &str)] = &[
    (Rest, "", "crate"),
    (Base, "", "artifact_bytes astro body_axes chi2 constants dop format frame geometry_quality id ils integrity sagnac sample_grid tolerances validate"),
    (Base, "astro", "angles anomaly constants covariance data elements equinoctial error frames input_range lambert local_orbital_frame math qsw rounded sgp4_cpp_oracle state time tolerances xml"),
    (Base, "astro::bodies", "sun_moon"),
    (Base, "astro::constants", "astro earth geometry models physics time units"),
    (Base, "astro::constants::models", "broadcast iers proj pz90"),
    (Base, "astro::data", "iau2000a iers"),
    (Base, "astro::frames", "iau2006 iau2006_data iers2010 nutation orientation precession transforms"),
    (Base, "astro::frames::iers2010", "date rotation series"),
    (Base, "astro::math", "ad angles brent cephes dual dyadic exact fast_math fast_math_exp fdlibm interp kepler least_squares linear mat3 netlib phase polynomial portable robust rotation special vec3 wide"),
    (Base, "astro::math::cephes", "coefficients"),
    (Base, "astro::math::exact", "bound bounded bounded_lanes dd elementary lane quick rough tables wide wide_elementary"),
    (Base, "astro::math::exact::bounded", "carried"),
    (Base, "astro::math::fast_math", "power_tables"),
    (Base, "astro::math::netlib", "lstsq small_matrix"),
    (Base, "astro::time", "ccsds civil convert eop exact gnss gps_coord iso8601 label label_civil model rtklib scales"),
    (Base, "astro::time::eop", "c04 finals leap_seconds parse_common sha1"),
    (Base, "dop", "angular"),
    (Base, "estimation", "primitives recipe substrate"),
    (Base, "estimation::substrate", "ambiguity frames normal parameters qc range rows"),
    (Base, "format", "columns fmtnum kvn records tokens"),
    (Orbits, "astro", "almanac apparent atmosphere attitude bodies body_frames cdm conjunction coverage de doppler events forces integrators iod ndm observation oem omm opm passes propagator relative rf sgp4 space_weather spk tca tdm tle"),
    (Orbits, "astro::almanac", "discrete eclipse ecliptic phases planets seasons transits"),
    (Orbits, "astro::atmosphere", "tables"),
    (Orbits, "astro::attitude", "gnss"),
    (Orbits, "astro::attitude::gnss", "block brent cache geometry laws orekit search"),
    (Orbits, "astro::bodies", "observe rise_set"),
    (Orbits, "astro::body_frames", "iau iau_data moon pck spice_math surface"),
    (Orbits, "astro::conjunction", "alfano plane"),
    (Orbits, "astro::events", "discrete eclipse root season trait"),
    (Orbits, "astro::events::eclipse", "gradient orekit"),
    (Orbits, "astro::forces", "albedo composite drag ecom empirical geopotential icgem j2 relativity scaled si srp third_body tides trait two_body zonal"),
    (Orbits, "astro::forces::empirical", "orekit"),
    (Orbits, "astro::forces::zonal", "orekit"),
    (Orbits, "astro::integrators", "dp54 dp853 dp853_events dp853_tableau rk4 tableau"),
    (Orbits, "astro::ndm", "covariance_block epoch header kvn text xml_tree"),
    (Orbits, "astro::passes", "events"),
    (Orbits, "astro::propagator", "analytic api controller covariance decay dense_output driver dynamics numerical result tt variational"),
    (Orbits, "astro::propagator::analytic", "brouwer_lyddane eckstein_hechler elements fixed_point orekit_elements"),
    (Orbits, "astro::propagator::analytic::brouwer_lyddane", "orekit_replay"),
    (Orbits, "astro::propagator::analytic::eckstein_hechler", "orekit_reference"),
    (Orbits, "astro::sgp4", "fit vallado"),
    (Orbits, "astro::sgp4::vallado", "vallado_time"),
    (Orbits, "astro::spk", "exact interpolation propagation segments"),
    (Orbits, "astro::tca", "bounds catalog"),
    (Formats, "", "antenna antex atmosphere bias broadcast combinations crinex data ephemeris_types error exact_cache frame_catalog frequencies geoid glonass gnss_almanac gnss_signal has igs_erp ionex navigation nmea ntrip rinex rinex_clock rinex_common rinex_nav rinex_obs rinex_qc rtcm sbas_id sp3 terrain terrain_store tropo"),
    (Formats, "atmosphere", "ionosphere troposphere"),
    (Formats, "broadcast", "cnav"),
    (Formats, "exact_cache", "directory native prune retired"),
    (Formats, "exact_cache::directory", "sys"),
    (Formats, "frame_catalog", "plate_motion"),
    (Formats, "geoid", "datum formats interpolation"),
    (Formats, "gnss_almanac", "eval sem yuma"),
    (Formats, "igs_erp", "eval parse zonal_tides"),
    (Formats, "ionex", "carrier grid header klobuchar nequick_g nequick_g_data samples slant tec_grid write"),
    (Formats, "ionex::nequick_g", "exact series"),
    (Formats, "navigation", "lnav"),
    (Formats, "nmea", "epoch fields sentence write"),
    (Formats, "ntrip", "chunk gga machine request response sourcetable"),
    (Formats, "rinex", "clock crinex nav observations qc"),
    (Formats, "rinex_clock", "derived epoch header numeric policy record"),
    (Formats, "rinex_nav", "body frames geo header held modern store version write"),
    (Formats, "rinex_obs", "write"),
    (Formats, "rtcm", "antenna bits code_phase_bias crc encode_error ephemeris framing legacy lli msm network ssr station system transformation vtec"),
    (Formats, "sbas", "format message"),
    (Formats, "sp3", "combine continuity coverage exact grid interp interpolant interpolant_store provenance rtklib sample_axis samples verify write"),
    (Formats, "sp3::interpolant_store", "epochs"),
    (Formats, "tropo", "saastamoinen vmf zwd"),
    (Positioning, "", "araim dgnss error_metrics estimation geodesic geofence geometry observables positioning quality sbas sbas_pl source_localization spp ssr staleness static_positioning tides velocity"),
    (Positioning, "araim", "exact fault_modes graded integrity_solver ism mhss protection reliability residue subset_solutions"),
    (Positioning, "estimation", "track"),
    (Positioning, "geodesic", "polygon"),
    (Positioning, "observables", "precise"),
    (Positioning, "quality", "normality"),
    (Positioning, "quality::normality", "shapiro_wilk shapiro_wilk_tables"),
    (Positioning, "sbas", "grid_points point_index source store"),
    (Positioning, "sbas_pl", "error_model"),
    (Positioning, "spp", "broadcast_source config estpos fallback ionosphere nequick_memo nequick_source rtklib source stiff_lsq"),
    (Positioning, "tides", "ocean ocean_rtklib pole"),
    (Positioning, "velocity", "estvel"),
    (Rest, "", "acquisition ambiguity broadcast_comparison broadcast_fit carrier_phase celestrak_gp clock_stability constellation ephemeris fusion geodetic_time_series inertial observation_qc orbit orbit_determination orbit_scoring ppp_corrections precise_positioning prediction_quality prelude qc_obs reduced_orbit rtk rtk_filter sat_metadata satellite_events scenario sidereal signal static_reference_station terrain_horizon"),
    (Rest, "acquisition", "centers failures issues redirect retry sources walk"),
    (Rest, "estimation", "strategies"),
    (Rest, "fusion", "ekf error_state loose serial smoother state tight timesync ukf"),
    (Rest, "inertial", "config frames imu mechanization sim state"),
    (Rest, "observation_qc", "multipath report_html report_text"),
    (Rest, "orbit_determination", "orekit parameters"),
    (Rest, "orbit_determination::orekit", "qr shift"),
    (Rest, "orbit_scoring", "attitude"),
    (Rest, "precise_positioning", "auto_init cycle_slip defaults fixed float kinematic model normal prep raim residual_ionosphere rows rtklib_filter rtklib_ppp tec temporal types velocity"),
    (Rest, "precise_positioning::rtklib_ppp", "antenna residuals sun"),
    (Rest, "reduced_orbit", "time"),
    (Rest, "rtk_filter", "antenna arc defaults fixed float model moving_baseline normal relpos relpos_tide rinex_arc rows search state update"),
    (Rest, "satellite_events", "broadcast clock orbit recovery series"),
    (Rest, "signal", "analysis"),
    (Rest, "terrain_horizon", "sealed"),
];

fn layer_table(rows: &[(Layer, &str, &str)]) -> BTreeMap<String, Layer> {
    let mut table = BTreeMap::new();
    for &(layer, parent, children) in rows {
        for name in children.split_whitespace() {
            let path = join(parent, name);
            assert!(
                table.insert(path.clone(), layer).is_none(),
                "duplicate layer for {path}"
            );
        }
    }
    table
}

static LAYERS: LazyLock<BTreeMap<String, Layer>> = LazyLock::new(|| layer_table(MODULES));

fn join(parent: &str, name: &str) -> String {
    if parent.is_empty() || parent == "crate" {
        name.to_string()
    } else {
        format!("{parent}::{name}")
    }
}

fn foundation(module: &str) -> bool {
    matches!(
        module.split("::").next(),
        Some(
            "astro"
                | "constants"
                | "format"
                | "frame"
                | "id"
                | "sample_grid"
                | "tolerances"
                | "validate"
        )
    )
}

fn permitted(from: &str, target: &str) -> bool {
    (!foundation(from) || foundation(target))
        && LAYERS
            .get(from)
            .zip(LAYERS.get(target))
            .is_some_and(|(&a, &b)| a.permits(b))
}

// The public module, defining module and individual names. Only the public
// imports are exceptions. Using an item through its shorter path is still a
// dependency on the defining layer.
const KEPT_PUBLIC_PATHS: &[(&str, &str, &str)] = &[
    // The astronomy entry point exposes kernel readers and frame rotations.
    ("astro", "astro::spk", "inertial_frame_name inertial_frame_rotation DafByteOrder DafFileRecord DafSpk Spk SpkError SpkKernels SpkSegmentDescriptor SpkState SpkStateVector"),
    // GNSS attitude accepts trajectories evaluated by orbit scoring.
    ("astro::attitude::gnss", "orbit_scoring::attitude", "OrbitAttitudeTrajectory"),
    // The catalog exposes a GP reader that also needs TLE and OMM decoding.
    ("data", "celestrak_gp", "parse_celestrak_gp_response CelestrakGpPayload CelestrakGpRecord CelestrakGpRecordError CelestrakGpRejectedRecord CelestrakGpRejectionReason CelestrakGpResponse CelestrakGpStructuralError CelestrakTleRecord"),
    // Kinematic metrics take a PPP solution.
    ("error_metrics", "precise_positioning::kinematic", "metrics_from_kinematic_solution"),
    // The general estimator dispatches to RTK and PPP as well as SPP.
    ("estimation", "estimation::strategies", "estimate EstimateError EstimateInput EstimateOptions EstimateOutput ResolvedStrategy"),
    // Static station solutions include carrier-phase processing.
    ("positioning", "static_reference_station", "solve_static_reference_station_rinex StaticReferenceCarrierRinexOptions StaticReferenceCarrierSolution StaticReferenceCodeSolution StaticReferenceEpochDiagnostic StaticReferenceFixStatus StaticReferenceModeError StaticReferenceModeReport StaticReferenceModeStatus StaticReferenceStationCovariance StaticReferenceStationError StaticReferenceStationMode StaticReferenceStationRinexOptions StaticReferenceStationSolution"),
];

fn kept_paths() -> impl Iterator<Item = (&'static str, &'static str, &'static str)> {
    KEPT_PUBLIC_PATHS.iter().flat_map(|&(from, target, names)| {
        names
            .split_whitespace()
            .map(move |name| (from, target, name))
    })
}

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

type Aliases = BTreeMap<String, String>;

#[derive(Debug)]
struct Include {
    file: String,
    line: usize,
    module: String,
    aliases: Aliases,
}

#[derive(Debug, Default)]
struct FileScan {
    escapes: Vec<Escape>,
    children: Vec<ChildModule>,
    includes: Vec<Include>,
    modules: Vec<(usize, String)>,
    kept: Vec<(String, String)>,
    kept_names: Vec<(usize, String)>,
}

#[derive(Debug, Default)]
struct Walk {
    errors: Vec<String>,
    modules: BTreeSet<String>,
    files: Vec<PathBuf>,
    kept: Vec<(String, String)>,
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

/// The module defining a name, following the crate root's common short paths.
/// All other root items belong to the complete API.
fn owner(path: &str) -> &str {
    let mut prefix = path;
    loop {
        if LAYERS.contains_key(prefix) {
            return prefix;
        }
        let Some((parent, name)) = prefix.rsplit_once("::") else {
            return match prefix {
                "GnssSystem" | "GnssSatelliteId" | "SatelliteIdError" => "id",
                "Wgs84Geodetic" => "frame",
                "Result" | "Error" => "error",
                _ => "crate",
            };
        };
        if let Some((_, target, _)) =
            kept_paths().find(|&(module, _, item)| parent == module && item == name)
        {
            return target;
        }
        prefix = parent;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PathKind {
    Code,
    Import,
    Reexport,
}

/// A single path, after expanding any braces in a use tree.
struct SourcePath<'a> {
    parts: Vec<&'a str>,
    line: usize,
    alias: Option<&'a str>,
    variable: Option<&'a str>,
    kind: PathKind,
}

impl SourcePath<'_> {
    fn spelling(&self) -> String {
        let mut path = self.parts.join("::");
        if let Some(alias) = self.alias {
            path.push_str(" as ");
            path.push_str(alias);
        }
        path
    }

    /// A parent and a child may be in different layers, as with
    /// `sbas::message` and `sbas::store`. Resolve the whole path first.
    fn resolve(&self, from: &str, aliases: &Aliases) -> Option<String> {
        let (&first, rest) = self.parts.split_first()?;
        let mut destination = match first {
            "crate" | "sidereon_core" => "crate".to_string(),
            "self" => from.to_string(),
            "super" => parent(from).to_string(),
            name => {
                if let Some(module) = aliases.get(name) {
                    module.clone()
                } else {
                    let child = join(from, name);
                    if !LAYERS.contains_key(&child) {
                        return None;
                    }
                    child
                }
            }
        };
        for &name in rest {
            match name {
                "self" | "*" => (),
                "super" => destination = parent(&destination).to_string(),
                _ => destination = join(&destination, name),
            }
        }
        Some(destination)
    }

    fn check(&self, from: &str, destination: &str, scan: &mut FileScan) {
        if let Some(name) = self.variable {
            scan.escapes.push(Escape {
                line: self.line,
                path: format!(
                    "{}::${name}: write the path out or list it explicitly",
                    self.spelling()
                ),
            });
            return;
        }
        if destination != "crate"
            && (!foundation(from) || foundation(destination))
            && permitted(from, owner(destination))
            && !conceals_dependency(from, destination)
        {
            return;
        }
        if self.kind == PathKind::Reexport
            && self.alias.is_none()
            && self.parts.last() != Some(&"*")
        {
            if let Some((_, _, name)) = kept_paths()
                .find(|&(module, target, name)| from == module && destination == join(target, name))
            {
                scan.kept.push((from.to_string(), name.to_string()));
                return;
            }
        }
        scan.escapes.push(Escape {
            line: self.line,
            path: self.spelling(),
        });
    }
}

fn parent(module: &str) -> &str {
    module.rsplit_once("::").map_or("crate", |(p, _)| p)
}

/// Importing a module or glob can put both its submodules and their public
/// re-exports in reach without another crate-qualified path.
fn conceals_dependency(from: &str, module: &str) -> bool {
    if !LAYERS.contains_key(module) {
        return false;
    }
    let below = |path: &str| {
        path.strip_prefix(module)
            .is_some_and(|suffix| suffix.starts_with("::"))
    };
    KEPT_PUBLIC_PATHS
        .iter()
        .any(|&(path, target, _)| (path == module || below(path)) && !permitted(from, target))
        || LAYERS
            .keys()
            .any(|child| below(child) && !permitted(from, child))
}

fn ident(token: Option<&Lexed>) -> Option<&str> {
    match &token?.token {
        Token::Ident(name) => Some(name),
        _ => None,
    }
}

/// Expand grouped imports at every depth, including grouped `super` chains.
fn read_path<'a>(
    tokens: &'a [Lexed],
    mut parts: Vec<&'a str>,
    kind: PathKind,
    paths: &mut Vec<SourcePath<'a>>,
) {
    let mut i = usize::from(tokens.first().is_some_and(|t| t.token == Token::PathSep));
    while let Some(token) = tokens.get(i) {
        match &token.token {
            Token::Ident(name) => parts.push(name),
            Token::Punct('*') => parts.push("*"),
            Token::Punct('{') if kind != PathKind::Code => {
                let end = group_end(tokens, i);
                for term in split_terms(&tokens[i + 1..end]) {
                    read_path(term, parts.clone(), kind, paths);
                }
                return;
            }
            Token::Punct('$') if parts.is_empty() && ident(tokens.get(i + 1)) == Some("crate") => {
                i += 1;
                parts.push("crate");
            }
            Token::Punct('$') if !parts.is_empty() => {
                paths.push(SourcePath {
                    parts,
                    line: token.line,
                    alias: None,
                    variable: Some(ident(tokens.get(i + 1)).unwrap_or("")),
                    kind,
                });
                return;
            }
            _ => return,
        }
        i += 1;
        if tokens.get(i).map(|t| &t.token) != Some(&Token::PathSep)
            || tokens
                .get(i + 1)
                .is_some_and(|t| t.token == Token::Punct('<'))
        {
            let alias = if kind != PathKind::Code && ident(tokens.get(i)) == Some("as") {
                ident(tokens.get(i + 1))
            } else {
                None
            };
            paths.push(SourcePath {
                parts,
                line: token.line,
                alias,
                variable: None,
                kind,
            });
            return;
        }
        i += 1;
    }
}

/// Imports are visible throughout their block, even above the declaration.
/// Resolve module aliases before following paths rooted at them. Names left
/// over after this pass (for example `std`) are outside the module table.
fn check_imports(
    from: &str,
    mut imports: Vec<SourcePath<'_>>,
    aliases: &mut Aliases,
    scan: &mut FileScan,
) {
    loop {
        let before = imports.len();
        imports.retain(|path| {
            let Some(destination) = path.resolve(from, aliases) else {
                return true;
            };
            path.check(from, &destination, scan);
            if LAYERS.contains_key(&destination) && path.parts.last() != Some(&"*") {
                let name = path
                    .alias
                    .or_else(|| path.parts.iter().rev().find(|&&s| s != "self").copied());
                if let Some(name) = name {
                    aliases.insert(name.to_string(), destination);
                }
            }
            false
        });
        if imports.is_empty() || imports.len() == before {
            return;
        }
    }
}

/// Read all attributes together. A later `cfg(test)` also removes paths in
/// earlier attributes on the item.
fn attributes<'a>(
    tokens: &'a [Lexed],
    i: &mut usize,
    code: &mut Vec<SourcePath<'a>>,
) -> Option<String> {
    let mut file = None;
    let before = code.len();
    let mut test_only = false;
    while tokens.get(*i).is_some_and(|t| t.token == Token::Punct('#')) {
        let inner = tokens
            .get(*i + 1)
            .is_some_and(|t| t.token == Token::Punct('!'));
        let open = *i + 1 + usize::from(inner);
        if !tokens
            .get(open)
            .is_some_and(|t| t.token == Token::Punct('['))
        {
            break;
        }
        let close = group_end(tokens, open);
        let attr = &tokens[open + 1..close];
        *i = close + 1;
        if cfg_is_test_only(attr) {
            if inner {
                *i = tokens.len();
                return None;
            }
            test_only = true;
        }
        if let Some(path) = path_value(attr) {
            file = Some(path);
        }
        if ident(attr.first()) != Some("doc") {
            for j in 0..attr.len() {
                code_path(attr, j, code);
            }
        }
    }
    if test_only {
        code.truncate(before);
        *i = item_end(tokens, *i);
        return None;
    }
    file
}

fn code_path<'a>(tokens: &'a [Lexed], i: usize, paths: &mut Vec<SourcePath<'a>>) {
    if tokens.get(i + 1).is_some_and(|t| t.token == Token::PathSep)
        && (i == 0
            || tokens[i - 1].token != Token::PathSep
            || is_ident(&tokens[i], "sidereon_core"))
        && matches!(tokens[i].token, Token::Ident(_))
    {
        read_path(&tokens[i..], Vec::new(), PathKind::Code, paths);
    }
}

fn include_path(args: &[Lexed]) -> Option<&str> {
    let (first, rest) = args.split_first()?;
    match &first.token {
        Token::Str(path)
            if rest.is_empty() || (rest.len() == 1 && rest[0].token == Token::Punct(',')) =>
        {
            Some(path)
        }
        _ => None,
    }
}

/// Scan a module body or a nested block. Braces start a new import scope.
/// Inline modules also start a new module path and do not inherit imports.
fn scan_block(
    tokens: &[Lexed],
    current: &str,
    inline: &mut Vec<String>,
    inherited: &Aliases,
    scan: &mut FileScan,
) {
    let token = |i: usize| tokens.get(i).map(|lexed| &lexed.token);
    let mut imports = Vec::new();
    let mut code = Vec::new();
    let mut blocks = Vec::new();
    let mut includes = Vec::new();
    let mut path_attribute = None;
    let mut i = 0;
    while i < tokens.len() {
        let line = tokens[i].line;
        match &tokens[i].token {
            Token::Punct('#') => {
                let start = i;
                path_attribute = attributes(tokens, &mut i, &mut code);
                if i > start {
                    continue;
                }
            }
            Token::Ident(word) if word == "mod" => {
                if let Some(Token::Ident(name)) = token(i + 1) {
                    let child = join(current, name);
                    scan.modules.push((line, child.clone()));
                    match token(i + 2) {
                        Some(Token::Punct(';')) => {
                            let mut path = inline.clone();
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
                            let end = group_end(tokens, i + 2);
                            inline.push(name.clone());
                            scan_block(&tokens[i + 3..end], &child, inline, &BTreeMap::new(), scan);
                            inline.pop();
                            path_attribute = None;
                            i = end + 1;
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            Token::Ident(word) if word == "use" => {
                let end = item_end(tokens, i);
                let kind = if i > 0 && is_ident(&tokens[i - 1], "pub") {
                    PathKind::Reexport
                } else {
                    PathKind::Import
                };
                read_path(&tokens[i + 1..end], Vec::new(), kind, &mut imports);
                i = end;
                continue;
            }
            Token::Ident(word) if word == "include" && token(i + 1) == Some(&Token::Punct('!')) => {
                let end = group_end(tokens, i + 2);
                match include_path(&tokens[i + 3..end]) {
                    Some(file) => includes.push((file, line)),
                    None => scan.escapes.push(Escape {
                        line,
                        path: "include! needs a literal source file path".to_string(),
                    }),
                }
                i = end + 1;
                continue;
            }
            Token::Ident(word)
                if word == "self"
                    && i > 0
                    && is_ident(&tokens[i - 1], "crate")
                    && ident(tokens.get(i + 1)) == Some("as") =>
            {
                let alias = ident(tokens.get(i + 2)).unwrap_or("_");
                if current != "crate" || alias != "sidereon_core" {
                    scan.escapes.push(Escape {
                        line,
                        path: format!("extern crate self as {alias}"),
                    });
                }
            }
            Token::Ident(word) => {
                // A bare use inside the module that keeps a public name
                // would depend on the upper layer just as a full path does.
                if (word == "OrbitAttitudeTrajectory" && foundation(current))
                    || KEPT_PUBLIC_PATHS.iter().any(|&(m, _, names)| {
                        m == current && names.split_whitespace().any(|name| name == word)
                    })
                {
                    scan.kept_names.push((line, word.clone()));
                }
                code_path(tokens, i, &mut code);
            }
            Token::Punct('{') => {
                let end = group_end(tokens, i);
                blocks.push(&tokens[i + 1..end]);
                i = end + 1;
                continue;
            }
            Token::Punct(';') => path_attribute = None,
            _ => {}
        }
        i += 1;
    }

    let mut aliases = std::borrow::Cow::Borrowed(inherited);
    if !imports.is_empty() {
        check_imports(current, imports, aliases.to_mut(), scan);
    }
    for path in code {
        if let Some(destination) = path.resolve(current, &aliases) {
            path.check(current, &destination, scan);
        }
    }
    for (file, line) in includes {
        scan.includes.push(Include {
            file: file.to_string(),
            line,
            module: current.to_string(),
            aliases: aliases.as_ref().clone(),
        });
    }
    for block in blocks {
        scan_block(block, current, inline, &aliases, scan);
    }
}

fn scan_in_scope(source: &str, module: &str, aliases: &Aliases) -> FileScan {
    let mut scan = FileScan::default();
    scan_block(&lex(source), module, &mut Vec::new(), aliases, &mut scan);
    // Imports are resolved before the code in their block.
    scan.escapes.sort_by_key(|escape| escape.line);
    scan
}

fn record_scan(file: &Path, scan: FileScan, walk: &mut Walk) {
    for (line, name) in scan.modules {
        if !LAYERS.contains_key(&name) {
            walk.errors.push(format!(
                "{}:{line}: no layer for module {name}",
                file.display()
            ));
        }
        walk.modules.insert(name);
    }
    for escape in scan.escapes {
        walk.errors.push(format!(
            "{}:{}: {}",
            file.display(),
            escape.line,
            escape.path
        ));
    }
    for (line, name) in scan.kept_names {
        walk.errors.push(format!(
            "{}:{line}: {name} is only available for re-export",
            file.display()
        ));
    }
    walk.kept.extend(scan.kept);
}

/// Included files keep the caller's module path. Their own relative paths
/// start at the directory containing the included file.
fn walk_file(
    file: &Path,
    module: &str,
    inherited: Option<&Aliases>,
    walk: &mut Walk,
    read: &impl Fn(&Path) -> String,
) {
    let mut scan = scan_in_scope(&read(file), module, inherited.unwrap_or(&Aliases::new()));
    walk.files.push(file.to_path_buf());

    let children = std::mem::take(&mut scan.children);
    let includes = std::mem::take(&mut scan.includes);
    record_scan(file, scan, walk);
    let directory = file.parent().expect("source directory");
    for include in includes {
        let source = directory.join(include.file);
        assert_ne!(
            file,
            source,
            "{}:{}: recursive include!",
            file.display(),
            include.line
        );
        walk_file(&source, &include.module, Some(&include.aliases), walk, read);
    }
    let children_directory = if inherited.is_some()
        || file
            .file_name()
            .is_some_and(|name| name == "mod.rs" || name == "lib.rs")
    {
        directory.to_path_buf()
    } else {
        directory.join(file.file_stem().expect("source file stem"))
    };
    for child in children {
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
        let child_module = join(module, &child.path.join("::"));
        walk_file(&child_file, &child_module, None, walk, read);
    }
}

#[test]
fn astro_and_its_lower_modules_use_nothing_above_them() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut walk = Walk::default();
    walk.modules.insert("crate".to_string());
    walk_file(&source.join("lib.rs"), "crate", None, &mut walk, &|file| {
        fs::read_to_string(file).unwrap_or_else(|error| panic!("read {}: {error}", file.display()))
    });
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

    for path in LAYERS.keys() {
        if !walk.modules.contains(path) {
            walk.errors
                .push(format!("no module for layer entry {path}"));
        }
    }
    for (from, _, name) in kept_paths() {
        let count = walk
            .kept
            .iter()
            .filter(|(m, item)| m == from && item == name)
            .count();
        if count != 1 {
            walk.errors
                .push(format!("{from} must re-export {name} once, found {count}"));
        }
    }
    assert!(
        walk.errors.is_empty(),
        "library dependencies outside their layers:\n{}",
        walk.errors.join("\n")
    );
}

fn scan_source(source: &str, module: &[String]) -> FileScan {
    scan_in_scope(source, &module.join("::"), &Aliases::new())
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
        [
            "crate::orbit_scoring::qsw_rotation",
            "crate::orbit_scoring::qsw_reference_rotation"
        ]
    );
    assert_eq!(
        escapes(
            "use crate::{astro::math::wide::Wide, ephemeris::{BroadcastEphemeris, Sp3}, *};",
            &["astro", "attitude", "gnss", "block"]
        ),
        [
            "crate::ephemeris::BroadcastEphemeris",
            "crate::ephemeris::Sp3",
            "crate::*"
        ]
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
        ["self::super::super::sp3::Sp3"]
    );
    assert_eq!(
        escapes(
            "use super::{scales::Scale, super::{math::wide, sp3::Sp3}};",
            &["astro", "time"]
        ),
        ["super::super::math::wide", "super::super::sp3::Sp3"]
    );
    assert_eq!(
        escapes(
            "use crate as root; use super::super as top; pub(super) fn f() {}",
            &["astro", "time"]
        ),
        ["crate as root", "super::super as top"]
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
    let module = [
        "astro".to_string(),
        "attitude".to_string(),
        "gnss".to_string(),
    ];
    let lines: Vec<usize> = scan_source(source, &module)
        .kept_names
        .into_iter()
        .map(|(line, _)| line)
        .collect();
    assert_eq!(scan_source(source, &module).kept.len(), 1);
    assert_eq!(lines, [4]);
}

#[test]
fn unlisted_and_inline_modules_need_a_layer() {
    let source = "mod extra;\nmod inner { mod nested; }";
    let mut walk = Walk::default();
    record_scan(
        Path::new("sp3/mod.rs"),
        scan_source(source, &["sp3".into()]),
        &mut walk,
    );
    assert_eq!(
        walk.errors,
        [
            "sp3/mod.rs:1: no layer for module sp3::extra",
            "sp3/mod.rs:2: no layer for module sp3::inner",
            "sp3/mod.rs:2: no layer for module sp3::inner::nested",
        ]
    );
}

#[test]
#[should_panic(expected = "duplicate layer for astro::time")]
fn a_module_cannot_belong_to_two_layers() {
    layer_table(&[(Base, "astro", "time"), (Orbits, "astro", "time")]);
}

#[test]
fn each_layer_rejects_dependencies_outside_its_set() {
    for (module, path) in [
        ("dop", "crate::astro::spk::Spk"),
        ("dop", "crate::sbas::message::SbasBlock"),
        ("dop", "crate::quality::chi2_inv"),
        ("astro::spk", "crate::sp3::Sp3"),
        ("sp3", "crate::astro::spk::Spk"),
        ("sp3", "crate::sbas::store::SbasIgp"),
        ("spp", "crate::astro::omm::Omm"),
        ("spp", "crate::rtk::solve"),
        ("astro::time", "crate::dop::Dop"),
        ("constants", "crate::chi2::chi2_inv"),
        ("astro::time", "crate::GnssSystem"),
        ("estimation::recipe", "super::strategies::estimate"),
        ("estimation", "strategies::EstimateOptions"),
        ("sbas::format", "super::store::SbasIgp"),
    ] {
        let mut walk = Walk::default();
        let module = module.split("::").map(String::from).collect::<Vec<_>>();
        record_scan(
            Path::new("input.rs"),
            scan_source(&format!("// import\nuse {path};"), &module),
            &mut walk,
        );
        assert_eq!(walk.errors, [format!("input.rs:2: {path}")], "{module:?}");
    }
    assert!(escapes("use crate::sbas::message::SbasBlock;", &["sp3"]).is_empty());
    assert!(escapes("use crate::astro::bodies::sun_moon::SunMoon;", &["tides"]).is_empty());
    assert!(escapes(
        "use crate::{sp3::Sp3, astro::spk::Spk, spp::solve};",
        &["rtk"]
    )
    .is_empty());
}

#[test]
fn a_public_exception_allows_only_the_listed_reexport() {
    let path = "crate::celestrak_gp::CelestrakGpRecord";
    let scan = scan_source(&format!("pub use {path};"), &["data".into()]);
    assert_eq!(scan.kept, [("data".into(), "CelestrakGpRecord".into())]);
    for source in [
        "use crate::celestrak_gp::CelestrakGpRecord;",
        "pub(crate) use crate::celestrak_gp::CelestrakGpRecord;",
        "pub use crate::celestrak_gp::CelestrakGpRecord as Record;",
        "pub use crate::celestrak_gp::*;",
        "pub use crate::celestrak_gp::{CelestrakGpRecord, unrelated};",
        "fn f(_: crate::data::CelestrakGpRecord) {}",
    ] {
        assert_eq!(escapes(source, &["data"]).len(), 1, "{source}");
    }
    assert_eq!(
        escapes(
            "use crate::positioning::StaticReferenceStationError;",
            &["spp"]
        )
        .len(),
        1
    );
}

#[test]
fn groups_and_aliases_cannot_hide_a_layer_crossing() {
    for source in [
        "use crate::{self as root};",
        "use ::sidereon_core as root;",
        "extern crate self as root;",
        "use super::{super::{self as root}};",
        "use crate::{astro::{self as a}};",
        "use crate::astro::*;",
        "use crate::data::*;",
        "use crate::data as d;",
        "use crate::{astro::{math, spk::{Spk as Kernel}}};",
        "use super::{super::{astro::spk::*}};",
        "#[cfg(any(test,feature=\"mmap\"))] use crate::spp::solve;",
    ] {
        assert_eq!(escapes(source, &["sp3", "interp"]).len(), 1, "{source}");
    }
}

#[test]
fn ancestors_of_public_exceptions_cannot_be_aliased_or_globbed() {
    let module = &["astro", "spk"];
    assert_eq!(
        escapes("use crate::astro::attitude as a;", module),
        ["crate::astro::attitude as a"]
    );
    assert!(escapes("use crate::astro::math as a;", module).is_empty());
    assert_eq!(
        escapes(
            "use crate::astro::attitude::*; use gnss::OrbitAttitudeTrajectory as T;",
            module
        ),
        ["crate::astro::attitude::*"]
    );
    assert!(escapes("use crate::astro::math::*; use wide::Wide as W;", module).is_empty());
}

#[test]
fn imports_follow_local_module_aliases() {
    let module = &["astro", "spk"];
    let bad = "use crate::astro::attitude as a; use a::gnss::OrbitAttitudeTrajectory as Hidden;";
    assert_eq!(
        escapes(bad, module),
        [
            "crate::astro::attitude as a",
            "a::gnss::OrbitAttitudeTrajectory as Hidden"
        ]
    );
    let good = "use crate::astro::math as a; use a::wide::Wide as Value;";
    assert!(escapes(good, module).is_empty());
    let nested =
        "fn f() { use a::gnss::OrbitAttitudeTrajectory as T; } use crate::astro::{attitude as a};";
    assert_eq!(
        escapes(nested, module),
        [
            "crate::astro::attitude as a",
            "a::gnss::OrbitAttitudeTrajectory as T"
        ]
    );
    assert_eq!(
        escapes("extern crate self as root;", module),
        ["extern crate self as root"]
    );
}

#[test]
fn literal_includes_are_checked_in_the_callers_module() {
    let check = |extra: &str| {
        let mut walk = Walk::default();
        walk_file(
            Path::new("dop/mod.rs"),
            "dop",
            None,
            &mut walk,
            &|file| match file.to_str().unwrap() {
                "dop/mod.rs" => {
                    r#"mod angular { include!("extra.rs"); use crate::id as ids; }"#.into()
                }
                "dop/extra.rs" => extra.into(),
                "dop/more.rs" => "type Value = super::DopError;".into(),
                _ => panic!("unexpected file {}", file.display()),
            },
        );
        walk
    };
    let bad = check("mod unlisted {}\ntype Missed = crate::quality::RaimInput;");
    assert_eq!(
        bad.errors,
        [
            "dop/extra.rs:1: no layer for module dop::angular::unlisted",
            "dop/extra.rs:2: crate::quality::RaimInput",
        ]
    );
    let unresolved = check("macro_rules! m { ($n:ident) => { type T = ids::$n; }; }");
    assert_eq!(
        unresolved.errors,
        ["dop/extra.rs:1: ids::$n: write the path out or list it explicitly"]
    );
    let good = check(r##"use ids::GnssSystem; include!(r#"more.rs"#,);"##);
    assert!(good.errors.is_empty(), "{:?}", good.errors);
    assert_eq!(good.files.len(), 3);
}

#[test]
fn production_includes_require_a_literal_path() {
    let bad = r#"include!(concat!("more", ".rs"));"#;
    assert_eq!(
        escapes(bad, &["dop"]),
        ["include! needs a literal source file path"]
    );
    assert!(escapes(&format!("#[cfg(test)] {bad}"), &["dop"]).is_empty());
    assert!(escapes(r#"include_str!("more.rs");"#, &["dop"]).is_empty());
}

#[test]
fn macro_paths_must_name_the_module() {
    let bad = "macro_rules! bump { ($m:ident) => { type T = crate::$m::RaimResult; }; }";
    assert_eq!(
        escapes(bad, &["dop"]),
        ["crate::$m: write the path out or list it explicitly"]
    );
    assert_eq!(
        escapes(
            "macro_rules! m { () => { use $crate::quality::RaimResult; }; }",
            &["dop"]
        ),
        ["crate::quality::RaimResult"]
    );
    let good = "macro_rules! bump { () => { type T = $crate::id::GnssSystem; }; }";
    assert!(escapes(good, &["dop"]).is_empty());
    assert_eq!(escapes("use crate::{astro::$m::Thing};", &["dop"]).len(), 1);
    assert!(escapes("fn f() { f64::$name(x) }", &["dop"]).is_empty());
}

#[test]
fn attribute_paths_count_but_documentation_and_test_items_do_not() {
    let bad = "#[derive(Clone, crate::quality::MySerialize)] struct Example;";
    assert_eq!(escapes(bad, &["dop"]), ["crate::quality::MySerialize"]);
    assert!(escapes(
        "#[derive(crate::id::MySerialize)] struct Example;",
        &["dop"]
    )
    .is_empty());
    assert_eq!(
        escapes(
            "#[cfg_attr(feature = \"mmap\", derive(crate::quality::MySerialize))] struct Example;",
            &["dop"]
        ),
        ["crate::quality::MySerialize"]
    );
    let allowed = r#"
        #[doc = "crate::quality::MySerialize"]
        #[doc = stringify!(crate::quality::MySerialize)]
        struct Example;
        #[derive(crate::quality::MySerialize)]
        #[cfg(test)]
        struct Test;
    "#;
    assert!(escapes(allowed, &["dop"]).is_empty());
}
