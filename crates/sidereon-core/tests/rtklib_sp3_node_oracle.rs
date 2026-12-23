#![cfg(sidereon_repo_tests)]

#[path = "common/rtklib_provenance.rs"]
mod rtklib_provenance;

use serde_json::Value;
use sha2::{Digest, Sha256};
use sidereon_core::astro::time::civil::j2000_seconds;
use sidereon_core::astro::time::{ExactEpoch, ExactEpochQuery, Instant, RtklibEpoch, Validated};
use sidereon_core::constants::C_M_S;
use sidereon_core::ephemeris::{
    EpochWindow, InterpolationNodes, MmapPreciseEphemerisInterpolant, PreciseEphemerisInterpolant,
    Sp3, Sp3InterpolationOptions, Sp3State,
};
use sidereon_core::geometry::{
    azimuth_elevation_rtklib, dop_rtklib, dop_series, visible, DopOptions, VisibilityOptions,
};
use sidereon_core::observables::{ObservableEphemerisSource, ObservableState, ObservablesError};
use sidereon_core::positioning::{
    ClockRelativity, Corrections, EphemerisSource, KlobucharCoeffs, Observation, PseudorangeCode,
    SolveInputs, SurfaceMet,
};
use sidereon_core::static_positioning::{solve_static, StaticEpoch, StaticSolveOptions};
use sidereon_core::{Error, GnssSatelliteId, GnssSystem};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

const ORACLE: &str = include_str!("fixtures/sp3/rtklib_sp3_node_oracle.json");
const GEOMETRY_SP3: &str = "tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3";
const STATIC_SP3: &str = "tests/fixtures/sp3/trimmed_go_static.sp3";
const NAV_RINEX: &str = "tests/fixtures/nav/BRDM00DLR_S_20201760000_01D_MN.rnx";
const RTKLIB_REVISION: &str = "75a2e56275485b21a67bd35bc94bbeb8936e1a74";
const RTKLIB_SOURCE_URL: &str =
    "https://github.com/rtklibexplorer/RTKLIB/tree/75a2e56275485b21a67bd35bc94bbeb8936e1a74";
const NAV_SHA256: &str = "778e99a30b9fc3f2ea2844219f459535a9060645ec6accf89d83410154db5c53";

fn oracle() -> Value {
    serde_json::from_str(ORACLE).expect("parse RTKLIB SP3 oracle")
}

fn fixture_bytes(relative_path: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(relative_path);
    std::fs::read(path).expect("read oracle input fixture")
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn assert_fixture_provenance(document: &Value) {
    rtklib_provenance::assert_provenance(
        document,
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74",
        "fixtures-generators/rtklib_sp3_oracle/generate.sh",
        true,
    );
    let provenance = &document["provenance"];
    assert_eq!(provenance["repository"], "rtklibexplorer/RTKLIB");
    assert_eq!(provenance["branch"], "demo5");
    assert_eq!(provenance["revision"], RTKLIB_REVISION);
    assert_eq!(provenance["source_url"], RTKLIB_SOURCE_URL);
    assert_eq!(
        provenance["generator"],
        "fixtures-generators/rtklib_sp3_oracle/generate.sh"
    );
    let source_functions: Vec<_> = provenance["source_functions"]
        .as_array()
        .expect("RTKLIB source function references")
        .iter()
        .map(|value| value.as_str().expect("source function reference"))
        .collect();
    assert_eq!(
        source_functions,
        vec![
            "preceph.c:peph2pos/pephpos",
            "rtkcmn.c:satazel/dops",
            "pntpos.c:pntpos"
        ]
    );

    let geometry_path = GEOMETRY_SP3.strip_prefix("tests/fixtures/").unwrap();
    let static_path = STATIC_SP3.strip_prefix("tests/fixtures/").unwrap();
    let navigation_path = NAV_RINEX.strip_prefix("tests/fixtures/nav/").unwrap();
    assert_eq!(provenance["geometry_fixture"], geometry_path);
    assert_eq!(provenance["static_fixture"], static_path);
    assert_eq!(provenance["navigation_file"], navigation_path);
    assert_eq!(
        provenance["navigation_source_url"],
        "https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2020/176/BRDM00DLR_S_20201760000_01D_MN.rnx.gz"
    );

    let geometry_hash = sha256_hex(&fixture_bytes(GEOMETRY_SP3));
    let static_hash = sha256_hex(&fixture_bytes(STATIC_SP3));
    let navigation_hash = sha256_hex(&fixture_bytes(NAV_RINEX));
    assert_eq!(
        provenance["geometry_sha256"].as_str(),
        Some(geometry_hash.as_str())
    );
    assert_eq!(
        provenance["static_sha256"].as_str(),
        Some(static_hash.as_str())
    );
    assert_eq!(provenance["navigation_sha256"].as_str(), Some(NAV_SHA256));
    assert_eq!(
        provenance["navigation_sha256"].as_str(),
        Some(navigation_hash.as_str())
    );
}

fn sp3(relative_path: &str) -> Sp3 {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(relative_path);
    Sp3::parse(&std::fs::read(path).expect("read SP3 fixture")).expect("parse SP3 fixture")
}

fn geometry_with_epoch_blocks(
    time_system: &str,
    mut edit: impl FnMut(usize, &str) -> Option<String>,
) -> Sp3 {
    let original = String::from_utf8(fixture_bytes(GEOMETRY_SP3)).unwrap();
    let mut blocks = original
        .trim_end()
        .strip_suffix("\nEOF")
        .unwrap()
        .split("\n*");
    let mut product = blocks
        .next()
        .unwrap()
        .replacen("%c M  cc GPS", time_system, 1);
    for (index, block) in blocks.enumerate() {
        if let Some(block) = edit(index, block) {
            product.push_str("\n*");
            product.push_str(&block);
        }
    }
    product.push_str("\nEOF\n");
    Sp3::parse_str(&product).unwrap()
}

struct RecordingEphemerisSource<'a> {
    source: &'a Sp3,
    states: RefCell<BTreeMap<GnssSatelliteId, RecordedState>>,
}

struct RecordedState {
    epoch: ExactEpochQuery,
    position: [f64; 3],
    clock: f64,
}

impl EphemerisSource for RecordingEphemerisSource<'_> {
    fn position_clock_at_j2000_s(
        &self,
        satellite: GnssSatelliteId,
        epoch_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.source
            .position_clock_at_j2000_s(satellite, epoch_j2000_s)
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        satellite: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection: &ExactEpochQuery,
    ) -> Result<Option<Validated<f64>>, sidereon_core::Error> {
        self.source
            .try_transmit_epoch_clock_at_epoch_query(satellite, epoch, selection)
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        satellite: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection: &ExactEpochQuery,
    ) -> Result<Option<Validated<([f64; 3], f64, Option<f64>)>>, sidereon_core::Error> {
        let state = self
            .source
            .try_position_clock_group_delay_selected_at_epoch_query(satellite, epoch, selection)?;
        if let Some(state) = &state {
            let (position, clock, _) = state.value;
            let previous = self.states.borrow_mut().insert(
                satellite,
                RecordedState {
                    epoch: epoch.clone(),
                    position,
                    clock,
                },
            );
            if let Some(previous) = previous {
                assert_eq!(previous.epoch, *epoch);
                assert_eq!(
                    previous.position.map(f64::to_bits),
                    position.map(f64::to_bits)
                );
                assert_eq!(previous.clock.to_bits(), clock.to_bits());
            }
        }
        Ok(state)
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        satellite: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        position_m: [f64; 3],
    ) -> sidereon_core::positioning::ClockRelativity {
        self.source
            .clock_relativity_for_state_at_epoch_query(satellite, epoch, position_m)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        satellite: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection: &ExactEpochQuery,
    ) -> f64 {
        self.source
            .ephemeris_variance_at_epoch_query(satellite, epoch, selection)
    }
}

fn static_fixture_epochs(baseline: &Value) -> [StaticEpoch; 2] {
    let satellites = baseline["input_satellites"]
        .as_array()
        .expect("RTKLIB input satellite identifiers");
    let pseudoranges = baseline["pseudoranges_m"]
        .as_array()
        .expect("RTKLIB input pseudoranges");
    assert_eq!(satellites.len(), 8);
    assert_eq!(pseudoranges.len(), satellites.len());
    let observations = satellites
        .iter()
        .zip(pseudoranges)
        .map(|(satellite, pseudorange)| Observation {
            satellite_id: satellite_id(satellite),
            pseudorange_m: pseudorange.as_f64().expect("pseudorange"),
        })
        .collect();
    let inputs = SolveInputs {
        observations,
        t_rx_j2000_s: 646_272_000.0,
        t_rx_second_of_day_s: 43_200.0,
        day_of_year: 176.5,
        initial_guess: [4.5e6, 0.5e6, 4.5e6, 0.0],
        corrections: Corrections::NONE,
        klobuchar: KlobucharCoeffs {
            alpha: [0.0; 4],
            beta: [0.0; 4],
        },
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: BTreeMap::new(),
        met: SurfaceMet::default(),
        robust: None,
        pseudorange_code: PseudorangeCode::SingleFrequency,
        qzss_clock: Default::default(),
        troposphere_model: Default::default(),
    };
    let epoch = StaticEpoch::from_solve_inputs(inputs);
    [epoch.clone(), epoch]
}

fn satellite_id(value: &Value) -> GnssSatelliteId {
    value
        .as_str()
        .expect("satellite identifier")
        .parse()
        .expect("valid satellite identifier")
}

fn vector3(value: &Value) -> [f64; 3] {
    let components = value.as_array().expect("three vector components");
    assert_eq!(components.len(), 3);
    [
        components[0].as_f64().expect("x component"),
        components[1].as_f64().expect("y component"),
        components[2].as_f64().expect("z component"),
    ]
}

fn hex_bits(field: &Value) -> u64 {
    u64::from_str_radix(field.as_str().expect("hexadecimal bits"), 16).unwrap()
}

fn bits<const N: usize>(field: &Value) -> [u64; N] {
    core::array::from_fn(|i| hex_bits(&field[i]))
}

fn geometry_epoch() -> RtklibEpoch {
    RtklibEpoch::from_civil(2020, 6, 24, 12, 0, 0.0).unwrap()
}

fn assert_product_state(source: &Sp3, row: &Value, epoch: f64) {
    // The rows reach past the first and last records.
    let options = source.interpolation_options().with_extrapolate(true);
    let source = &source.clone().with_interpolation_options(options);
    let satellite = satellite_id(&row["id"]);
    let position_bits: [u64; 3] = bits(&row["position_ecef_m_bits"]);
    let clock_bits = hex_bits(&row["product_clock_s_bits"]);
    let state = source.position_at_j2000_seconds(satellite, epoch).unwrap();
    let whole = epoch.floor();
    let fraction = epoch - whole;
    // A binary64 fraction is a whole number of nanoseconds exactly when its
    // denominator divides 2^9, the power of two in 10^9.
    let instant_state = ((fraction * 512.0).fract() == 0.0).then(|| {
        let nanos = whole as i128 * 1_000_000_000 + (fraction * 1.0e9) as i128;
        let instant = Instant::from_nanos(source.header.time_scale, nanos);
        source.position(satellite, instant).unwrap()
    });
    let observable = source
        .observable_state_at_j2000_s(satellite, epoch)
        .unwrap();
    let (position, clock) = source.position_clock_at_j2000_s(satellite, epoch).unwrap();
    for (label, position, clock) in [
        ("seconds", state.position.as_array(), state.clock_s.unwrap()),
        (
            "observable",
            observable.position_ecef_m,
            observable.clock_s.unwrap(),
        ),
        ("position and clock", position, clock),
    ]
    .into_iter()
    .chain(
        instant_state.map(|state| ("instant", state.position.as_array(), state.clock_s.unwrap())),
    ) {
        assert_eq!(
            position.map(f64::to_bits),
            position_bits,
            "{label} {satellite} at {epoch}"
        );
        assert_eq!(
            clock.to_bits(),
            clock_bits,
            "{label} {satellite} at {epoch}"
        );
    }
}

#[test]
fn default_sp3_product_nodes_match_rtklib() {
    let document = oracle();
    assert_fixture_provenance(&document);
    let source = sp3(GEOMETRY_SP3);
    let epoch = j2000_seconds(2020, 6, 24, 12, 0, 0.0);
    let rows = document["geometry"]["satellites"].as_array().unwrap();
    assert!(!rows.is_empty());
    for row in rows {
        assert_product_state(&source, row, epoch);
    }
}

#[test]
fn default_sp3_interior_and_edges_match_rtklib() {
    let document = oracle();
    let source = sp3(GEOMETRY_SP3);
    let product = String::from_utf8(fixture_bytes(GEOMETRY_SP3)).unwrap();
    let tai = Sp3::parse_str(&product.replacen("%c M  cc GPS", "%c M  cc TAI", 1)).unwrap();
    for row in document["pephpos_samples"]["full_product"]
        .as_array()
        .unwrap()
    {
        let epoch = f64::from_bits(hex_bits(&row["epoch_j2000_s_bits"]));
        assert_product_state(&source, row, epoch);
        assert_product_state(&tai, row, epoch);
    }
}

#[test]
fn default_sp3_fractional_utc_nodes_match_rtklib() {
    let document = oracle();
    let product = String::from_utf8(fixture_bytes(GEOMETRY_SP3)).unwrap();
    let mut utc = String::with_capacity(product.len());
    for line in product.lines() {
        if line.starts_with('*') {
            utc.push_str(&line[..20]);
            utc.push_str(" 0.12345678");
        } else if line.starts_with("%c M  cc GPS") {
            utc.push_str(&line.replacen("GPS", "UTC", 1));
        } else {
            utc.push_str(line);
        }
        utc.push('\n');
    }
    let source = Sp3::parse_str(&utc).unwrap();
    for row in document["fractional_utc_samples"].as_array().unwrap() {
        let epoch = f64::from_bits(hex_bits(&row["epoch_j2000_s_bits"]));
        assert_product_state(&source, row, epoch);
    }
}

#[test]
fn default_sp3_beside_an_outage_matches_the_rtklib_arc() {
    let document = oracle();
    let source = sp3("tests/fixtures/sp3/GAP_G01_20201760000_15M.sp3");
    for row in document["pephpos_samples"]["first_arc"].as_array().unwrap() {
        let epoch = f64::from_bits(hex_bits(&row["epoch_j2000_s_bits"]));
        assert_product_state(&source, row, epoch);
    }
}

const SHORT_ARC_SP3: &str = "tests/fixtures/sp3/GAP_G01_0055_20201760000_05M.sp3";

/// Position and product clock bits, or the refusal.
type StateBits = Result<([u64; 3], Option<u64>), Error>;

/// A product's parsed form, the cached interpolant built from it and the
/// reopened Version 3 store written from it.
struct ProductForms {
    parsed: Sp3,
    cached: PreciseEphemerisInterpolant,
    store: MmapPreciseEphemerisInterpolant<'static>,
    nodes: InterpolationNodes,
}

impl ProductForms {
    fn new(parsed: Sp3) -> Self {
        let cached = PreciseEphemerisInterpolant::from_sp3(&parsed);
        let bytes = parsed
            .precise_interpolant_store_bytes()
            .expect("serialize product store");
        assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), 3);
        let store = MmapPreciseEphemerisInterpolant::from_vec(bytes)
            .expect("open product store")
            .with_extrapolate(parsed.interpolation_options().extrapolate());
        let nodes = InterpolationNodes::for_sp3(&parsed);
        Self {
            parsed,
            cached,
            store,
            nodes,
        }
    }

    /// The state of `satellite` at `whole + fraction` J2000 seconds from the
    /// scalar, exact and `Instant` queries of every form, which must agree.
    fn state(&self, satellite: GnssSatelliteId, whole: i64, fraction: f64) -> StateBits {
        let seconds = whole as f64 + fraction;
        assert_eq!(seconds - whole as f64, fraction);
        let query = ExactEpoch::new(whole, 0)
            .unwrap()
            .query()
            .checked_add_binary_seconds(fraction)
            .unwrap();
        let state_bits = |state: Result<Sp3State, Error>| {
            state.map(|state| {
                (
                    state.position.as_array().map(f64::to_bits),
                    state.clock_s.map(f64::to_bits),
                )
            })
        };
        let mut states = vec![
            (
                "Sp3 seconds",
                state_bits(self.parsed.position_at_j2000_seconds(satellite, seconds)),
            ),
            (
                "Sp3 query",
                state_bits(self.parsed.position_at_epoch_query(satellite, &query)),
            ),
            (
                "from_sp3 seconds",
                state_bits(self.cached.position_at_j2000_seconds(satellite, seconds)),
            ),
            (
                "from_sp3 query",
                state_bits(self.cached.position_at_epoch_query(satellite, &query)),
            ),
            (
                "store seconds",
                state_bits(self.store.position_at_j2000_seconds(satellite, seconds)),
            ),
            (
                "store query",
                state_bits(self.store.position_at_epoch_query(satellite, &query)),
            ),
        ];
        // A binary64 fraction is a whole number of nanoseconds exactly when
        // its denominator divides 2^9, the power of two in 10^9.
        if (fraction * 512.0).fract() == 0.0 {
            let nanos = i128::from(whole) * 1_000_000_000 + (fraction * 1.0e9) as i128;
            let instant = Instant::from_nanos(self.parsed.header.time_scale, nanos);
            states.push((
                "Sp3 instant",
                state_bits(self.parsed.position(satellite, instant)),
            ));
        }
        for (label, state) in &states {
            assert_eq!(state, &states[0].1, "{label} {satellite} at {seconds}");
        }
        states.swap_remove(0).1
    }

    /// The ephemeris variance bits of `satellite` at `whole + fraction` J2000
    /// seconds from the scalar and exact queries of every form, which must
    /// agree.
    fn variance(&self, satellite: GnssSatelliteId, whole: i64, fraction: f64) -> u64 {
        let seconds = whole as f64 + fraction;
        let query = ExactEpoch::new(whole, 0)
            .unwrap()
            .query()
            .checked_add_binary_seconds(fraction)
            .unwrap();
        let sources: [(&str, &dyn EphemerisSource); 3] = [
            ("Sp3", &self.parsed),
            ("from_sp3", &self.cached),
            ("store", &self.store),
        ];
        let variances: Vec<(String, u64)> = sources
            .into_iter()
            .flat_map(|(label, source)| {
                [
                    (
                        format!("{label} seconds"),
                        source
                            .ephemeris_variance_m2(satellite, seconds, seconds)
                            .to_bits(),
                    ),
                    (
                        format!("{label} query"),
                        source
                            .ephemeris_variance_at_epoch_query(satellite, &query, &query)
                            .to_bits(),
                    ),
                ]
            })
            .collect();
        for (label, variance) in &variances {
            assert_eq!(
                *variance, variances[0].1,
                "{label} {satellite} at {seconds}"
            );
        }
        variances[0].1
    }

    /// The epochs of the nodes [`InterpolationNodes`] reports for the window
    /// holding `seconds` alone.
    fn selected_nodes(&self, satellite: GnssSatelliteId, seconds: f64) -> Vec<f64> {
        self.nodes
            .selected_nodes(satellite, EpochWindow::new(seconds, seconds).unwrap())
    }
}

/// G01 and G02 of the geometry product's epochs `epochs`, relabelled on a
/// 300 s grid from 00:00, without G01 at the epochs in `g01_absent`.
fn geometry_on_a_300_s_grid(epochs: core::ops::Range<usize>, g01_absent: &[usize]) -> Sp3 {
    geometry_with_epoch_blocks("%c M  cc GPS", |index, block| {
        if !epochs.contains(&index) {
            return None;
        }
        let (_, records) = block.split_once('\n').unwrap();
        let mut epoch = format!(
            "  2020  6 24 {:2}{:3}  0.00000000",
            index / 12,
            index % 12 * 5,
        );
        for record in records.lines() {
            if record.starts_with("PG02")
                || (record.starts_with("PG01") && !g01_absent.contains(&index))
            {
                epoch.push('\n');
                epoch.push_str(record);
            }
        }
        Some(epoch)
    })
}

fn short_arc_bracket_clock(document: &Value, bracket: &str, seconds: f64) -> u64 {
    let rows: Vec<_> = document["short_arc"]["clock_brackets"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| {
            row["bracket"] == bracket
                && row["epoch_whole_j2000_s"].as_i64().unwrap() as f64
                    + f64::from_bits(hex_bits(&row["epoch_fraction_s_bits"]))
                    == seconds
        })
        .collect();
    assert_eq!(rows.len(), 1, "{bracket} at {seconds}");
    hex_bits(&rows[0]["product_clock_s_bits"])
}

/// Whole and fractional J2000 seconds of a short-arc row.
fn short_arc_epoch(row: &Value) -> (i64, f64) {
    (
        row["epoch_whole_j2000_s"].as_i64().unwrap(),
        f64::from_bits(hex_bits(&row["epoch_fraction_s_bits"])),
    )
}

#[test]
fn default_sp3_serves_a_one_record_outage_from_the_complete_earlier_arc() {
    let document = oracle();
    let short_arc = &document["short_arc"];
    assert_eq!(
        short_arc["fixture"].as_str(),
        SHORT_ARC_SP3.strip_prefix("tests/fixtures/")
    );
    assert_eq!(
        short_arc["sha256"].as_str(),
        Some(sha256_hex(&fixture_bytes(SHORT_ARC_SP3)).as_str())
    );
    let forms = ProductForms::new(sp3(SHORT_ARC_SP3));
    let epochs = forms.parsed.epochs_j2000_seconds();
    assert_eq!(short_arc["epochs"].as_u64(), Some(13));
    assert_eq!(epochs.len(), 13);
    assert!(epochs.windows(2).all(|pair| pair[1] - pair[0] == 300.0));
    let g01: GnssSatelliteId = "G01".parse().unwrap();
    let g02: GnssSatelliteId = "G02".parse().unwrap();
    for index in 0..13 {
        let states = forms.parsed.states_at(index).unwrap();
        assert!(states[&g02].clock_s.is_some_and(|clock| clock != 0.0));
        assert_eq!(states.contains_key(&g01), index != 11, "epoch {index}");
        if index != 11 {
            assert!(states[&g01].clock_s.is_some_and(|clock| clock != 0.0));
        }
        assert!(forms.parsed.clock_records_at(index).unwrap().is_empty());
    }

    let rows = short_arc["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 15);
    let mut served_midpoint = false;
    for row in rows {
        let satellite = satellite_id(&row["id"]);
        let (whole, fraction) = short_arc_epoch(row);
        let seconds = whole as f64 + fraction;
        let offset = f64::from_bits(hex_bits(&row["offset_s_bits"]));
        assert_eq!(row["node"], 10);
        assert_eq!(seconds - epochs[10], offset);
        let state = forms.state(satellite, whole, fraction);
        let variance = forms.variance(satellite, whole, fraction);
        let selected = forms.selected_nodes(satellite, seconds);
        let rtklib_state = || {
            (
                bits::<3>(&row["position_ecef_m_bits"]),
                hex_bits(&row["product_clock_s_bits"]),
            )
        };
        match (row["nav"].as_str().unwrap(), satellite == g01) {
            // Control: every G01 stencil of the full product from 00:50 on
            // reaches the outage, so RTKLIB has no state there.
            ("full_product", true) => assert_eq!(rtklib_variance(row), None, "{row}"),
            // The complete arc alone in `nav_t.peph`, up to one spacing past
            // its end. At the midpoint the product clock holds the 01:00
            // record, which the separate bracket evaluates; the arc alone
            // holds the 00:50 clock there.
            ("complete_arc_fallback", true) if offset <= 300.0 => {
                let (position, arc_clock) = rtklib_state();
                let clock = if offset == 300.0 {
                    served_midpoint = true;
                    let held = short_arc_bracket_clock(&document, "later_record_alone", seconds);
                    assert_ne!(held, arc_clock);
                    held
                } else {
                    arc_clock
                };
                assert_eq!(state, Ok((position, Some(clock))), "{row}");
                let expected = rtklib_variance(row).expect("complete arc variance");
                assert!(expected > 0.0);
                assert_eq!(variance, expected.to_bits(), "{row}");
                assert_eq!(selected, epochs[..11].to_vec(), "{row}");
            }
            // RTKLIB serves the arc alone farther out, but a query more than
            // one spacing past it is beyond the selection's reach.
            ("complete_arc_fallback", true) => {
                assert_eq!(row["pephpos_status"], 1);
                assert_eq!(
                    state,
                    Err(Error::InsufficientPreciseNodes {
                        sat: g01,
                        nodes: 1,
                        required: 11,
                    }),
                    "{row}"
                );
                assert_eq!(variance, 0.0_f64.to_bits());
                assert!(selected.is_empty());
            }
            // G02 keeps the default whole-product stencil.
            ("full_product", false) => {
                let (position, clock) = rtklib_state();
                assert_eq!(state, Ok((position, Some(clock))), "{row}");
                assert_eq!(variance, rtklib_variance(row).unwrap().to_bits(), "{row}");
                assert_eq!(selected, epochs[2..].to_vec(), "{row}");
            }
            other => panic!("unexpected short-arc row {other:?}"),
        }
    }
    assert!(served_midpoint);
}

#[test]
fn sp3_gap_arc_selection_prefers_a_complete_run_within_one_spacing() {
    let g01: GnssSatelliteId = "G01".parse().unwrap();
    let g02: GnssSatelliteId = "G02".parse().unwrap();
    let insufficient = |nodes| Error::InsufficientPreciseNodes {
        sat: g01,
        nodes,
        required: 11,
    };
    // Just beyond a limit: 2^-20 s, exact in both the scalar and split forms.
    let delta = 1.0 / 1_048_576.0;
    let policies = [
        Sp3InterpolationOptions::DEFAULT,
        Sp3InterpolationOptions::new(1.25).unwrap(),
        Sp3InterpolationOptions::new(1.9).unwrap(),
    ]
    .map(|options| options.with_extrapolate(true));
    // (product epochs, G01 absent at, query grid index, offset, the G01 run
    // that serves it or the refusal)
    type Case = (
        core::ops::Range<usize>,
        &'static [usize],
        i64,
        f64,
        Result<core::ops::RangeInclusive<usize>, Error>,
    );
    let cases: [Case; 13] = [
        // The later run is short: the complete earlier run serves through
        // the midpoint, one spacing past its end, and not beyond it.
        (0..13, &[11], 11, -delta, Ok(0..=10)),
        (0..13, &[11], 11, 0.0, Ok(0..=10)),
        (0..13, &[11], 11, delta, Err(insufficient(1))),
        // Mirrored: the complete later run is preferred from the midpoint.
        (0..13, &[1], 1, -delta, Err(insufficient(1))),
        (0..13, &[1], 1, 0.0, Ok(2..=12)),
        (0..13, &[1], 1, delta, Ok(2..=12)),
        // Both runs short: the preferred run's count is the refusal.
        (0..13, &[5], 5, -delta, Err(insufficient(5))),
        (0..13, &[5], 5, 0.0, Err(insufficient(7))),
        // Both runs complete: the preferred run serves.
        (0..23, &[11], 11, -delta, Ok(0..=10)),
        (0..23, &[11], 11, 0.0, Ok(12..=22)),
        // A three-spacing gap is unserved more than one spacing from the
        // earlier run, and the short later run is preferred one spacing
        // before it with the earlier run two spacings away.
        (0..14, &[11, 12], 11, 0.0, Ok(0..=10)),
        (0..14, &[11, 12], 11, delta, Err(Error::EpochOutOfRange)),
        (0..14, &[11, 12], 12, 0.0, Err(insufficient(1))),
    ];
    for (epochs, g01_absent, index, offset, expected) in cases {
        let product = geometry_on_a_300_s_grid(epochs.clone(), g01_absent);
        let start_s = product.epochs_j2000_seconds()[0] as i64;
        let (whole, fraction) = if offset < 0.0 {
            (start_s + 300 * index - 1, 1.0 + offset)
        } else {
            (start_s + 300 * index, offset)
        };
        let seconds = whole as f64 + fraction;
        let label =
            format!("epochs {epochs:?} without G01 at {g01_absent:?}, index {index} {offset:+e}");
        // The run alone in the product supplies the expected stencil through
        // the default product recipe.
        let expected_position = expected.clone().map(|run| {
            let alone = ProductForms::new(
                geometry_on_a_300_s_grid(*run.start()..*run.end() + 1, &[])
                    .with_interpolation_options(policies[0]),
            );
            alone.state(g01, whole, fraction).unwrap().0
        });
        let mut default_position = None;
        for policy in policies {
            let forms = ProductForms::new(product.clone().with_interpolation_options(policy));
            let state = forms.state(g01, whole, fraction);
            let variance = forms.variance(g01, whole, fraction);
            let selected = forms.selected_nodes(g01, seconds);
            match &expected_position {
                Ok(position) => {
                    let (served, clock) = *state.as_ref().expect(&label);
                    assert_eq!(&served, position, "{label} {policy:?}");
                    assert!(clock.is_some(), "{label} {policy:?}");
                    assert!(f64::from_bits(variance) > 0.0, "{label} {policy:?}");
                    let run = expected.clone().unwrap();
                    let all = forms.parsed.epochs_j2000_seconds();
                    let run_epochs: Vec<f64> = run.map(|slot| all[slot - epochs.start]).collect();
                    assert_eq!(selected, run_epochs, "{label} {policy:?}");
                    default_position.get_or_insert(state.clone());
                    assert_eq!(
                        default_position.as_ref(),
                        Some(&state),
                        "{label} {policy:?}"
                    );
                }
                Err(error) => {
                    assert_eq!(state.as_ref().err(), Some(error), "{label} {policy:?}");
                    assert_eq!(variance, 0.0_f64.to_bits(), "{label} {policy:?}");
                    assert!(selected.is_empty(), "{label} {policy:?}");
                }
            }
        }
    }

    // Told to extrapolate, the default product stencil serves both satellites to 900 s
    // beyond the product, where G02 has no outage and G01's first eleven
    // epochs are complete, and refuses past it.
    let extrapolating =
        |product: Sp3| {
            ProductForms::new(product.with_interpolation_options(
                Sp3InterpolationOptions::DEFAULT.with_extrapolate(true),
            ))
        };
    let forms = extrapolating(geometry_on_a_300_s_grid(0..13, &[11]));
    let epochs = forms.parsed.epochs_j2000_seconds();
    let (first, last) = (epochs[0] as i64, epochs[12] as i64);
    for (satellite, served, beyond) in [
        (g01, (first - 900, 0.0), (first - 901, 1.0 - delta)),
        (g02, (last + 900, 0.0), (last + 900, delta)),
    ] {
        assert!(forms.state(satellite, served.0, served.1).is_ok());
        assert_eq!(
            forms.state(satellite, beyond.0, beyond.1),
            Err(Error::EpochOutOfRange)
        );
    }
    let alone = extrapolating(geometry_on_a_300_s_grid(0..11, &[]));
    assert_eq!(
        forms.state(g01, first - 900, 0.0).unwrap().0,
        alone.state(g01, first - 900, 0.0).unwrap().0
    );
}

#[test]
fn sp3_gap_arc_clock_brackets_stay_independent_of_the_selected_arc() {
    let document = oracle();
    let text = String::from_utf8(fixture_bytes(SHORT_ARC_SP3)).unwrap();
    let geometry = String::from_utf8(fixture_bytes(GEOMETRY_SP3)).unwrap();
    // The geometry product's G01 clock field at its twelfth epoch, the record
    // the short-arc product relabels to 00:55 and leaves out.
    let clock_field = geometry
        .split("\n*")
        .nth(12)
        .unwrap()
        .lines()
        .find(|line| line.starts_with("PG01"))
        .map(|line| &line[46..60])
        .unwrap();
    let placeholder = "PG01      0.000000      0.000000      0.000000 999999.999999";
    assert_eq!(text.matches(placeholder).count(), 1);
    let later_record = text
        .split("\n*")
        .nth(13)
        .unwrap()
        .lines()
        .find(|line| line.starts_with("PG01"))
        .unwrap();
    let clock_only = format!("PG01      0.000000      0.000000      0.000000{clock_field}");
    let with_event = |record: &str| format!("{record:<74}E");
    let variants = [
        ("outage", text.clone()),
        (
            "event at 01:00",
            text.replacen(later_record, &with_event(later_record), 1),
        ),
        (
            "clock-only at 00:55",
            text.replacen(placeholder, &clock_only, 1),
        ),
        (
            "event at a clock-only 00:55",
            text.replacen(placeholder, &with_event(&clock_only), 1),
        ),
    ];
    let complete_arc: Vec<&Value> = document["short_arc"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["nav"] == "complete_arc_fallback")
        .collect();
    let g01: GnssSatelliteId = "G01".parse().unwrap();
    for (label, product) in variants {
        let forms = ProductForms::new(Sp3::parse_str(&product).unwrap());
        let epochs = forms.parsed.epochs_j2000_seconds();
        let clock_only_record = forms.parsed.clock_record(g01, 11);
        assert_eq!(clock_only_record.is_ok(), label.contains("clock-only"));
        assert_eq!(
            clock_only_record.is_ok_and(|record| record.flags.clock_event),
            label.starts_with("event at a clock-only")
        );
        for offset in [299.5, 300.0] {
            let row = complete_arc
                .iter()
                .find(|row| f64::from_bits(hex_bits(&row["offset_s_bits"])) == offset)
                .unwrap();
            let (whole, fraction) = short_arc_epoch(row);
            let seconds = whole as f64 + fraction;
            let (position, clock) = forms.state(g01, whole, fraction).unwrap();
            // The selected arc and its variance do not follow the clock.
            assert_eq!(position, bits(&row["position_ecef_m_bits"]), "{label}");
            assert_eq!(
                forms.variance(g01, whole, fraction),
                rtklib_variance(row).unwrap().to_bits(),
                "{label}"
            );
            assert_eq!(forms.selected_nodes(g01, seconds), epochs[..11].to_vec());
            let expected_clock = match (label, offset == 300.0) {
                // The 00:50 clock is held beside the outage until the 01:00
                // record brackets the midpoint; its clock event does not
                // void a clock held before it.
                ("outage" | "event at 01:00", false) => {
                    Some(hex_bits(&row["product_clock_s_bits"]))
                }
                ("outage" | "event at 01:00", true) => Some(short_arc_bracket_clock(
                    &document,
                    "later_record_alone",
                    seconds,
                )),
                // A clock-only 00:55 record brackets the clock as a record
                // with an orbit would.
                ("clock-only at 00:55", _) | ("event at a clock-only 00:55", true) => Some(
                    short_arc_bracket_clock(&document, "clock_only_record", seconds),
                ),
                // Regression lock: the interval ending at a clock event has
                // no clock, beside a selected arc as anywhere.
                ("event at a clock-only 00:55", false) => None,
                _ => unreachable!(),
            };
            assert_eq!(clock, expected_clock, "{label} at {offset}");
        }
    }
}

#[test]
fn default_sp3_spans_a_whole_product_gap_with_a_complete_stencil() {
    let source = geometry_with_epoch_blocks("%c M  cc GPS", |index, block| {
        (!(30..41).contains(&index)).then(|| block.to_owned())
    });
    let document = oracle();
    let row = &document["pephpos_samples"]["whole_product_gap"][0];
    let epoch = f64::from_bits(hex_bits(&row["epoch_j2000_s_bits"]));
    let epochs = source.epochs_j2000_seconds();
    assert_eq!(
        (epoch - epochs[29]).to_bits(),
        (epochs[30] - epoch).to_bits()
    );
    assert_product_state(&source, row, epoch);

    let explicit_default = Sp3InterpolationOptions::new(1.5).unwrap();
    assert_eq!(explicit_default, Sp3InterpolationOptions::DEFAULT);
    let source = source.with_interpolation_options(explicit_default);
    assert_product_state(&source, row, epoch);

    let source = source.with_interpolation_options(Sp3InterpolationOptions::new(1.6).unwrap());
    assert!(source
        .position_at_j2000_seconds(satellite_id(&row["id"]), epoch)
        .is_err());
}

#[test]
fn default_sp3_preserves_both_utc_labels_at_a_positive_leap_second() {
    let source = geometry_with_epoch_blocks("%c M  cc UTC", |index, block| {
        let label = match index {
            0..=4 => format!("  2016 12 31 23 {:2}  0.50000000", 55 + index),
            5 => "  2016 12 31 23 59 60.50000000".to_owned(),
            6..=11 => format!("  2017  1  1  0 {:2}  0.50000000", index - 6),
            _ => return None,
        };
        let (_, records) = block.split_once('\n').unwrap();
        Some(format!("{label}\n{records}"))
    });
    let document = oracle();
    let rows = document["pephpos_samples"]["utc_leap_second"]
        .as_array()
        .unwrap();
    assert_eq!(rows.len(), 2);
    let satellite = "G01".parse().unwrap();
    let mut states = Vec::new();
    for row in rows {
        let index = row["epoch_index"].as_u64().unwrap() as usize;
        let state = source.position(satellite, source.epochs[index]).unwrap();
        assert_eq!(
            state.position.as_array().map(f64::to_bits),
            bits(&row["position_ecef_m_bits"])
        );
        assert_eq!(
            state.clock_s.unwrap().to_bits(),
            hex_bits(&row["product_clock_s_bits"])
        );
        states.push(state);
    }
    assert_ne!(states[0].position, states[1].position);
    assert_eq!(
        rows[1]["gps_whole_j2000_s"].as_i64().unwrap()
            - rows[0]["gps_whole_j2000_s"].as_i64().unwrap(),
        1
    );
    for row in rows {
        assert_eq!(hex_bits(&row["gps_fraction_s_bits"]), 0.5_f64.to_bits());
    }
}

#[test]
fn default_sp3_brackets_clock_only_records_and_respects_resets_beside_an_outage() {
    let make_source = |clock_event| {
        geometry_with_epoch_blocks("%c M  cc GPS", |index, block| match index {
            0..=10 => Some(block.to_owned()),
            11 => Some(
                block
                    .lines()
                    .map(|line| {
                        if line.starts_with("PG01") {
                            let record = format!(
                                "PG01      0.000000      0.000000      0.000000{}",
                                &line[46..]
                            );
                            if clock_event {
                                format!("{:<74}E", &record[..record.len().min(74)])
                            } else {
                                record
                            }
                        } else {
                            line.to_owned()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
            _ => None,
        })
    };
    // The oracle's rows reach past the last position of the satellite.
    let options = Sp3InterpolationOptions::DEFAULT.with_extrapolate(true);
    let continuous = make_source(false).with_interpolation_options(options);
    let resetting = make_source(true).with_interpolation_options(options);
    let document = oracle();
    let rows = document["pephpos_samples"]["clock_reset"]
        .as_array()
        .unwrap();
    assert_eq!(rows.len(), 2);
    let satellite = "G01".parse().unwrap();
    assert!(
        resetting
            .clock_record(satellite, 11)
            .unwrap()
            .flags
            .clock_event
    );
    let mut clocks = Vec::new();
    for row in rows {
        let epoch = f64::from_bits(hex_bits(&row["epoch_j2000_s_bits"]));
        let expected_position = bits(&row["position_ecef_m_bits"]);
        let continuous = continuous
            .position_at_j2000_seconds(satellite, epoch)
            .unwrap();
        let resetting = resetting
            .position_at_j2000_seconds(satellite, epoch)
            .unwrap();
        assert_eq!(
            continuous.position.as_array().map(f64::to_bits),
            expected_position
        );
        assert_eq!(
            resetting.position.as_array().map(f64::to_bits),
            expected_position
        );
        let clock = hex_bits(&row["product_clock_s_bits"]);
        assert_ne!(clock, hex_bits(&row["orbit_only_clock_s_bits"]));
        assert_eq!(continuous.clock_s.unwrap().to_bits(), clock);
        clocks.push((resetting.clock_s.map(f64::to_bits), clock));
    }
    assert_eq!(clocks[0].0, None);
    assert_eq!(clocks[1].0, Some(clocks[1].1));
}

#[test]
fn rtklib_peph2pos_matches_sp3_node_positions() {
    let document = oracle();
    assert_fixture_provenance(&document);
    let source = sp3(GEOMETRY_SP3);
    let rows = document["geometry"]["satellites"].as_array().unwrap();
    assert!(!rows.is_empty());
    for row in rows {
        let satellite = satellite_id(&row["id"]);
        let state = source.position_rtklib(satellite, geometry_epoch()).unwrap();
        assert_eq!(
            state.position.as_array().map(f64::to_bits),
            bits(&row["position_ecef_m_bits"]),
            "{satellite}"
        );
    }
}

#[test]
fn default_visibility_against_rtklib() {
    let document = oracle();
    let geometry = &document["geometry"];
    let source = sp3(GEOMETRY_SP3);
    let receiver = bits::<3>(&geometry["receiver_ecef_m_bits"]).map(f64::from_bits);
    let epoch = j2000_seconds(2020, 6, 24, 12, 0, 0.0);
    let mut options = VisibilityOptions::default();
    options.elevation_mask_deg = 10.0;
    options.systems = Some(BTreeSet::from([GnssSystem::Gps]));
    let visible_rows = visible(&source, source.satellites(), receiver, epoch, &options).unwrap();
    let expected_ids: BTreeSet<_> = geometry["visible_gps_mask10"]
        .as_array()
        .unwrap()
        .iter()
        .map(satellite_id)
        .collect();
    assert_eq!(
        visible_rows
            .iter()
            .map(|row| row.satellite)
            .collect::<BTreeSet<_>>(),
        expected_ids
    );
    for actual in visible_rows {
        let row = geometry["satellites"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| satellite_id(&row["id"]) == actual.satellite)
            .unwrap();
        assert_eq!(
            [actual.azimuth_deg, actual.elevation_deg].map(f64::to_bits),
            bits(&row["application_azel_deg_bits"]),
            "{}",
            actual.satellite,
        );
    }
}

#[test]
fn rtklib_satazel_matches_visibility_and_angles() {
    let document = oracle();
    let geometry = &document["geometry"];
    let source = sp3(GEOMETRY_SP3);
    let receiver = bits::<3>(&geometry["receiver_ecef_m_bits"]).map(f64::from_bits);
    let mut visible = BTreeSet::new();
    for row in geometry["satellites"].as_array().unwrap() {
        let satellite = satellite_id(&row["id"]);
        let state = source.position_rtklib(satellite, geometry_epoch()).unwrap();
        let angles = azimuth_elevation_rtklib(receiver, state.position.as_array());
        assert_eq!(
            angles.map(f64::to_bits),
            bits(&row["application_azel_rad_bits"]),
            "{satellite}"
        );
        if angles[1] >= 10.0 * (core::f64::consts::PI / 180.0) {
            visible.insert(satellite);
        }
    }
    let expected: BTreeSet<_> = geometry["visible_gps_mask10"]
        .as_array()
        .unwrap()
        .iter()
        .map(satellite_id)
        .collect();
    assert_eq!(visible, expected);
}

#[test]
fn default_dop_series_against_rtklib() {
    let document = oracle();
    let geometry = &document["geometry"];
    let source = sp3(GEOMETRY_SP3);
    let receiver = bits::<3>(&geometry["dop_receiver_ecef_m_bits"]).map(f64::from_bits);
    let epoch = j2000_seconds(2020, 6, 24, 12, 0, 0.0);
    let mut options = DopOptions::default();
    options.visibility.systems = Some(BTreeSet::from([GnssSystem::Gps]));
    let samples = dop_series(
        &source,
        source.satellites(),
        None,
        receiver,
        (epoch, epoch + 3600.0),
        300,
        &options,
    )
    .unwrap();
    let first = samples.first().unwrap();
    assert_eq!(first.step_index, 0);
    let expected_satellites: BTreeSet<_> = geometry["satellites"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["dop_visible_at_5_deg"] == true)
        .map(|row| satellite_id(&row["id"]))
        .collect();
    assert_eq!(
        first
            .geometry
            .satellites
            .iter()
            .copied()
            .collect::<BTreeSet<_>>(),
        expected_satellites
    );
    let dop = &first.geometry.dop;
    assert_eq!(
        [dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop].map(f64::to_bits),
        bits(&geometry["dops_mask5_bits"]),
    );
}

#[test]
fn default_visibility_and_dop_reject_positions_inside_the_geodist_radius() {
    struct Positions(BTreeMap<GnssSatelliteId, [f64; 3]>);

    impl ObservableEphemerisSource for Positions {
        fn observable_state_at_j2000_s(
            &self,
            satellite: GnssSatelliteId,
            _: f64,
        ) -> Result<ObservableState, ObservablesError> {
            Ok(ObservableState {
                position_ecef_m: *self
                    .0
                    .get(&satellite)
                    .ok_or(ObservablesError::NoEphemeris)?,
                clock_s: None,
            })
        }
    }

    let document = oracle();
    let case = &document["geodist_case"];
    let receiver = bits::<3>(&case["receiver_ecef_m_bits"]).map(f64::from_bits);
    let rows = case["satellites"].as_array().unwrap();
    let satellites: Vec<_> = rows.iter().map(|row| satellite_id(&row["id"])).collect();
    let source = Positions(
        satellites
            .iter()
            .copied()
            .zip(
                rows.iter()
                    .map(|row| bits::<3>(&row["position_ecef_m_bits"]).map(f64::from_bits)),
            )
            .collect(),
    );
    let accepted: BTreeMap<_, [u64; 2]> = satellites
        .iter()
        .copied()
        .zip(rows)
        .filter_map(|(satellite, row)| {
            let range = hex_bits(&row["range_m_bits"]);
            if f64::from_bits(range) <= 0.0 {
                assert_eq!(range, (-1.0_f64).to_bits());
                return None;
            }
            Some((satellite, bits(&row["azel_deg_bits"])))
        })
        .collect();
    assert_eq!(satellites.len() - accepted.len(), 1);

    let visible_rows = visible(
        &source,
        &satellites,
        receiver,
        0.0,
        &VisibilityOptions::default(),
    )
    .unwrap();
    assert_eq!(
        visible_rows
            .into_iter()
            .map(|row| {
                (
                    row.satellite,
                    [row.azimuth_deg, row.elevation_deg].map(f64::to_bits),
                )
            })
            .collect::<BTreeMap<_, _>>(),
        accepted
    );

    let series = dop_series(
        &source,
        &satellites,
        Some(&satellites),
        receiver,
        (0.0, 0.0),
        1,
        &DopOptions::default(),
    )
    .unwrap();
    assert_eq!(series.len(), 1);
    let geometry = &series[0].geometry;
    assert_eq!(
        geometry.satellites,
        accepted.keys().copied().collect::<Vec<_>>()
    );
    let dop = &geometry.dop;
    assert_eq!(
        [dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop].map(f64::to_bits),
        bits(&case["dop_bits"]),
    );
}

#[test]
fn rtklib_dops_matches_sp3_geometry() {
    let document = oracle();
    let geometry = &document["geometry"];
    let source = sp3(GEOMETRY_SP3);
    let receiver = bits::<3>(&geometry["dop_receiver_ecef_m_bits"]).map(f64::from_bits);
    let angles: Vec<_> = geometry["satellites"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let satellite = satellite_id(&row["id"]);
            let state = source.position_rtklib(satellite, geometry_epoch()).unwrap();
            let angles = azimuth_elevation_rtklib(receiver, state.position.as_array());
            assert_eq!(
                angles.map(f64::to_bits),
                bits(&row["dop_azel_rad_bits"]),
                "{satellite}"
            );
            angles
        })
        .collect();
    let dop = dop_rtklib(&angles, 5.0 * (core::f64::consts::PI / 180.0));
    assert_eq!(
        [dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop].map(f64::to_bits),
        bits(&geometry["dops_mask5_bits"])
    );
}

#[test]
fn default_static_solver_transmit_states_against_rtklib() {
    let document = oracle();
    let baseline = &document["go_fixture_static"];
    let source = sp3(STATIC_SP3);
    let recording = RecordingEphemerisSource {
        source: &source,
        states: RefCell::default(),
    };
    solve_static(
        &recording,
        &static_fixture_epochs(baseline),
        StaticSolveOptions::default(),
    )
    .unwrap();

    let states = recording.states.into_inner();
    let rows = baseline["sp3_tx_states"].as_array().unwrap();
    assert_eq!(states.len(), rows.len());
    for row in rows {
        let satellite = satellite_id(&row["id"]);
        let RecordedState {
            epoch,
            position,
            clock,
        } = &states[&satellite];
        let whole = row["transmit_epoch_whole_j2000_s"].as_i64().unwrap();
        assert_eq!(epoch.epoch().whole_seconds(), whole, "{satellite}");
        assert_eq!(
            epoch
                .seconds_since(ExactEpoch::new(whole, 0).unwrap())
                .to_bits(),
            hex_bits(&row["transmit_epoch_fraction_s_bits"]),
            "{satellite}"
        );
        assert_eq!(
            position.map(f64::to_bits),
            bits(&row["transmit_product_position_m_bits"]),
            "{satellite}"
        );
        assert_eq!(
            clock.to_bits(),
            hex_bits(&row["transmit_product_clock_s_bits"]),
            "{satellite}"
        );
    }
}

#[test]
fn rtklib_peph2pos_matches_transmit_epoch_and_state() {
    let document = oracle();
    let rows = document["go_fixture_static"]["sp3_tx_states"]
        .as_array()
        .unwrap();
    let source = sp3(STATIC_SP3);
    assert_eq!(rows.len(), 8);
    for row in rows {
        let satellite = satellite_id(&row["id"]);
        let pseudorange = f64::from_bits(hex_bits(&row["pseudorange_m_bits"]));
        let (epoch, state) = source
            .transmit_state_rtklib(satellite, geometry_epoch(), pseudorange)
            .unwrap();
        let (whole, fraction) = epoch.parts();
        assert_eq!(
            whole,
            row["transmit_epoch_whole_j2000_s"].as_i64().unwrap(),
            "{satellite}"
        );
        assert_eq!(
            fraction.to_bits(),
            hex_bits(&row["transmit_epoch_fraction_s_bits"]),
            "{satellite}"
        );
        let expected = bits::<6>(&row["state_bits"]);
        assert_eq!(
            state.position.as_array().map(f64::to_bits),
            expected[..3],
            "{satellite}"
        );
        assert_eq!(
            state.velocity.unwrap().as_array().map(f64::to_bits),
            expected[3..],
            "{satellite}"
        );
        assert_eq!(
            [state.clock_s.unwrap(), state.clock_rate_s_s.unwrap()].map(f64::to_bits),
            bits(&row["clock_bits"]),
            "{satellite}"
        );
    }
}

// The G08 clock is 0.000001 us, so the eccentricity term sets the last bits
// of the clock offset. Compiled `peph2pos` sums `dot3` in axis order; summing
// from the last axis gives a different result for this state.
#[test]
fn sp3_clock_offset_sums_the_eccentricity_term_in_axis_order() {
    let document = oracle();
    let case = &document["relativity_case"];
    let original = include_str!("fixtures/sp3/trimmed_go_static.sp3");
    let product: String = original
        .lines()
        .flat_map(|line| {
            if line.starts_with("PG08") {
                [&line[..46], "      0.000001", &line[60..], "\n"]
            } else {
                [line, "", "", "\n"]
            }
        })
        .collect();
    let source = Sp3::parse(product.as_bytes()).unwrap();
    let satellite = satellite_id(&case["id"]);
    let whole = case["epoch_whole_j2000_s"].as_i64().unwrap();
    let fraction = f64::from_bits(hex_bits(&case["epoch_fraction_s_bits"]));
    let transmit = document["go_fixture_static"]["sp3_tx_states"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == "G08")
        .unwrap();
    assert_eq!(
        whole,
        transmit["transmit_epoch_whole_j2000_s"].as_i64().unwrap()
    );
    assert_eq!(
        fraction.to_bits(),
        hex_bits(&transmit["transmit_epoch_fraction_s_bits"])
    );
    let expected_state: [u64; 6] = bits(&case["state_bits"]);
    let peph2pos_clock: [u64; 2] = bits(&case["clock_bits"]);

    let state = source
        .position_rtklib(satellite, RtklibEpoch::new(whole, fraction).unwrap())
        .unwrap();
    assert_eq!(
        state.position.as_array().map(f64::to_bits),
        expected_state[..3]
    );
    let velocity = state.velocity.unwrap().as_array();
    assert_eq!(velocity.map(f64::to_bits), expected_state[3..]);
    assert_eq!(
        [state.clock_s.unwrap(), state.clock_rate_s_s.unwrap()].map(f64::to_bits),
        peph2pos_clock
    );

    // The default evaluation and its relativity term give the same clock.
    let query = ExactEpoch::new(whole, 0)
        .unwrap()
        .query()
        .checked_add_binary_seconds(fraction)
        .unwrap();
    let default = source.position_at_epoch_query(satellite, &query).unwrap();
    let position = default.position.as_array();
    assert_eq!(
        position.map(f64::to_bits),
        bits(&case["product_position_m_bits"])
    );
    let clock = default.clock_s.unwrap();
    assert_eq!(clock.to_bits(), hex_bits(&case["product_clock_s_bits"]));
    let ClockRelativity::Term(term) = EphemerisSource::clock_relativity_for_state_at_epoch_query(
        &source, satellite, &query, position,
    ) else {
        panic!("relativity term");
    };
    assert_eq!((clock + term).to_bits(), peph2pos_clock[0]);

    let from_last_axis =
        position[2] * velocity[2] + position[1] * velocity[1] + position[0] * velocity[0];
    assert_ne!(
        (clock - 2.0 * from_last_axis / C_M_S / C_M_S).to_bits(),
        peph2pos_clock[0]
    );
}

#[test]
fn default_sp3_relativity_matches_peph2pos_at_transmit_epochs() {
    let document = oracle();
    let source = sp3(STATIC_SP3);
    let rows = document["go_fixture_static"]["sp3_tx_states"]
        .as_array()
        .unwrap();
    assert!(!rows.is_empty());
    for row in rows {
        let satellite = satellite_id(&row["id"]);
        let whole = row["transmit_epoch_whole_j2000_s"].as_i64().unwrap();
        let fraction = f64::from_bits(hex_bits(&row["transmit_epoch_fraction_s_bits"]));
        let query = ExactEpoch::new(whole, 0)
            .unwrap()
            .query()
            .checked_add_binary_seconds(fraction)
            .unwrap();
        let state = source.position_at_epoch_query(satellite, &query).unwrap();
        let position = state.position.as_array();
        assert_eq!(
            position.map(f64::to_bits),
            bits(&row["transmit_product_position_m_bits"]),
            "{satellite}"
        );
        let ClockRelativity::Term(term) =
            EphemerisSource::clock_relativity_for_state_at_epoch_query(
                &source, satellite, &query, position,
            )
        else {
            panic!("relativity term for {satellite}");
        };
        let peph2pos_clock = bits::<2>(&row["clock_bits"])[0];
        assert_eq!(
            (state.clock_s.unwrap() + term).to_bits(),
            peph2pos_clock,
            "{satellite}"
        );
    }
}

#[test]
fn rtklib_sp3_rate_requires_both_clock_samples() {
    let original = include_str!("fixtures/sp3/trimmed_go_static.sp3");
    let mut clock = None;
    let mut product = String::new();
    for line in original.lines() {
        if line.starts_with('*') {
            clock = if line.starts_with("*  2020  6 24 12  0 ") {
                Some("      1.000000")
            } else if line.starts_with("*  2020  6 24 12 15 ") {
                Some(" 999999.999999")
            } else {
                None
            };
        }
        if let Some(clock) = clock.filter(|_| line.starts_with("PG08")) {
            product.push_str(&line[..46]);
            product.push_str(clock);
            product.push_str(&line[60..]);
        } else {
            product.push_str(line);
        }
        product.push('\n');
    }
    let source = Sp3::parse(product.as_bytes()).unwrap();
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 8).unwrap();
    let epoch = RtklibEpoch::from_civil(2020, 6, 24, 12, 0, 0.0).unwrap();
    let state = source.position_rtklib(satellite, epoch).unwrap();
    assert!(state.clock_s.is_some());
    assert_eq!(state.clock_rate_s_s, None);
    let next = source
        .position_rtklib(satellite, epoch.checked_add_seconds(0.001).unwrap())
        .unwrap();
    assert_eq!(next.clock_s, None);
}

#[test]
fn rtklib_readsp3_sentinels_and_empty_epoch() {
    let document = oracle();
    let original = String::from_utf8(fixture_bytes(GEOMETRY_SP3)).unwrap();
    let mut product = String::with_capacity(original.len());
    let mut missing_epoch = false;
    for line in original.lines() {
        if line.starts_with('*') {
            missing_epoch = line.starts_with("*  2020  6 24 11 45 ");
        }
        if missing_epoch && line.starts_with('P') {
            product.push_str(&line[..4]);
            product.push_str("      0.000000 999999.999999      0.000000 999999.999999");
            product.push_str(&line[60..]);
        } else if line.starts_with("PG08") {
            product.push_str("PG08 999999.999999");
            product.push_str(&line[18..46]);
            product.push_str("-999999.999999");
            product.push_str(&line[60..]);
        } else if line.starts_with("PG10") {
            product.push_str("PG10 999999.999999 999999.999999 999999.999999");
            product.push_str(&line[46..]);
        } else {
            product.push_str(line);
        }
        product.push('\n');
    }
    let source = Sp3::parse(product.as_bytes()).unwrap();
    assert_eq!(
        source.epoch_count(),
        original
            .lines()
            .filter(|line| line.starts_with('*'))
            .count()
    );
    for row in document["sentinel_cases"].as_array().unwrap() {
        let satellite = satellite_id(&row["id"]);
        let epoch = j2000_seconds(2020, 6, 24, 12, 0, 0.0);
        let result = source.position_rtklib(satellite, geometry_epoch());
        if row["status"] == 0 {
            assert!(result.is_err(), "{satellite}");
            assert!(source.position_at_j2000_seconds(satellite, epoch).is_err());
        } else {
            if satellite.prn == 8 {
                let cached = PreciseEphemerisInterpolant::from_sp3(&source);
                let mapped = MmapPreciseEphemerisInterpolant::from_vec(
                    cached
                        .to_mmap_store_bytes()
                        .expect("serialize sentinel store"),
                )
                .expect("open sentinel store");
                assert_eq!(
                    source.position_at_j2000_seconds(satellite, epoch),
                    Err(Error::UnknownSatellite(satellite))
                );
                assert_eq!(
                    cached.position_at_j2000_seconds(satellite, epoch),
                    Err(Error::UnknownSatellite(satellite))
                );
                assert_eq!(
                    mapped.position_at_j2000_seconds(satellite, epoch),
                    Err(Error::UnknownSatellite(satellite))
                );
                assert!(matches!(
                    source.observable_state_at_j2000_s(satellite, epoch),
                    Err(ObservablesError::Ephemeris(Error::UnknownSatellite(sat))) if sat == satellite
                ));
                assert_eq!(source.position_clock_at_j2000_s(satellite, epoch), None);
            } else {
                assert_product_state(&source, row, epoch);
            }
            let state = result.unwrap();
            let expected = bits::<6>(&row["state_bits"]);
            assert_eq!(state.position.as_array().map(f64::to_bits), expected[..3]);
            assert_eq!(
                state.velocity.unwrap().as_array().map(f64::to_bits),
                expected[3..]
            );
            assert_eq!(
                [state.clock_s.unwrap(), state.clock_rate_s_s.unwrap()].map(f64::to_bits),
                bits(&row["clock_bits"])
            );
        }
    }
}

#[test]
fn default_sp3_rejects_sentinel_coordinates_and_signed_missing_clocks() {
    let original = String::from_utf8(fixture_bytes(GEOMETRY_SP3)).unwrap();
    let epoch = j2000_seconds(2020, 6, 24, 12, 0, 0.0);
    let g08 = GnssSatelliteId::new(GnssSystem::Gps, 8).unwrap();

    // Valid position with signed missing-clock sentinel `-999999.999999`:
    // default yields valid position with no clock, while opt-in reads the
    // sentinel side table as RTKLIB does.
    let mut signed_clock_only = String::with_capacity(original.len());
    for line in original.lines() {
        if line.starts_with("PG08") {
            signed_clock_only.push_str(&line[..46]);
            signed_clock_only.push_str("-999999.999999");
            signed_clock_only.push_str(&line[60..]);
        } else {
            signed_clock_only.push_str(line);
        }
        signed_clock_only.push('\n');
    }
    let clock_source = Sp3::parse(signed_clock_only.as_bytes()).unwrap();
    let clock_cached = PreciseEphemerisInterpolant::from_sp3(&clock_source);
    let clock_mapped = MmapPreciseEphemerisInterpolant::from_vec(
        clock_cached
            .to_mmap_store_bytes()
            .expect("serialize signed-clock store"),
    )
    .expect("open signed-clock store");
    let baseline = Sp3::parse(original.as_bytes()).unwrap();
    let default_state = clock_source.position_at_j2000_seconds(g08, epoch).unwrap();
    let cached_state = clock_cached.position_at_j2000_seconds(g08, epoch).unwrap();
    let mapped_state = clock_mapped.position_at_j2000_seconds(g08, epoch).unwrap();
    let baseline_state = baseline.position_at_j2000_seconds(g08, epoch).unwrap();
    assert_eq!(
        default_state.position.as_array().map(f64::to_bits),
        baseline_state.position.as_array().map(f64::to_bits)
    );
    assert_eq!(default_state.clock_s, None);
    for state in [cached_state, mapped_state] {
        assert_eq!(
            state.position.as_array().map(f64::to_bits),
            default_state.position.as_array().map(f64::to_bits)
        );
        assert_eq!(state.clock_s, None);
    }
    assert_eq!(
        clock_source
            .observable_state_at_j2000_s(g08, epoch)
            .unwrap()
            .clock_s,
        None
    );
    assert_eq!(clock_source.position_clock_at_j2000_s(g08, epoch), None);
    let rtklib_clock = clock_source
        .position_rtklib(g08, geometry_epoch())
        .unwrap()
        .clock_s
        .expect("opt-in reads signed clock sentinel");
    assert!(rtklib_clock < -0.99 && rtklib_clock > -1.01);

    // A single record whose X or Y coordinate holds the positive or negative
    // 999999.999999 sentinel has no default orbit node: querying its epoch
    // falls back to an adjacent outage-free arc or refuses the gap rather than
    // zeroing the sentinel coordinate.
    for (label, replacement) in [
        ("positive x sentinel", "PG08 999999.999999"),
        ("negative x sentinel", "PG08-999999.999999"),
    ] {
        let mut single_bad = String::with_capacity(original.len());
        let mut at_noon = false;
        for line in original.lines() {
            if line.starts_with('*') {
                at_noon = line.starts_with("*  2020  6 24 12  0 ");
            }
            if at_noon && line.starts_with("PG08") {
                single_bad.push_str(replacement);
                single_bad.push_str(&line[18..]);
            } else {
                single_bad.push_str(line);
            }
            single_bad.push('\n');
        }
        let source = Sp3::parse(single_bad.as_bytes()).unwrap();
        let cached = PreciseEphemerisInterpolant::from_sp3(&source);
        let mapped = MmapPreciseEphemerisInterpolant::from_vec(
            cached
                .to_mmap_store_bytes()
                .expect("serialize single-bad sentinel store"),
        )
        .expect("open single-bad sentinel store");
        let state = source
            .position_at_j2000_seconds(g08, epoch)
            .expect("single-epoch sentinel falls back to the adjacent arc");
        for other in [
            cached
                .position_at_j2000_seconds(g08, epoch)
                .expect("cached single-epoch sentinel"),
            mapped
                .position_at_j2000_seconds(g08, epoch)
                .expect("mapped single-epoch sentinel"),
        ] {
            assert_eq!(
                other.position.as_array().map(f64::to_bits),
                state.position.as_array().map(f64::to_bits),
                "{label}: cached/mapped position must match parsed Sp3"
            );
            assert_eq!(
                other.clock_s.map(f64::to_bits),
                state.clock_s.map(f64::to_bits),
                "{label}: cached/mapped clock must match parsed Sp3"
            );
        }
        let diff_m = [0, 1, 2]
            .map(|i| state.position.as_array()[i] - baseline_state.position.as_array()[i])
            .into_iter()
            .map(|d| d * d)
            .sum::<f64>()
            .sqrt();
        assert!(
            diff_m < 1.0,
            "{label}: expected adjacent-arc interpolation near the real orbit, got {diff_m} m off"
        );
        assert!(
            state.position.x_m.abs() > 1_000_000.0,
            "{label}: must not zero the sentinel coordinate"
        );
    }
}

#[test]
fn rtklib_pntpos_result_is_retained_as_an_independent_baseline() {
    let document = oracle();
    assert_fixture_provenance(&document);
    let baseline = &document["go_fixture_static"];
    let epoch: Vec<_> = baseline["epoch_gps"]
        .as_array()
        .expect("RTKLIB positioning epoch")
        .iter()
        .map(|value| value.as_i64().expect("epoch field"))
        .collect();
    assert_eq!(epoch, [2020, 6, 24, 12, 0, 0]);
    assert_eq!(baseline["options"]["ephemeris"], "precise");
    assert_eq!(
        baseline["options"]["elevation_mask_deg"].as_i64(),
        Some(-90)
    );
    assert_eq!(baseline["options"]["iono"], "off");
    assert_eq!(baseline["options"]["tropo"], "off");
    assert_eq!(baseline["status"].as_i64(), Some(1));
    assert_eq!(
        vector3(&baseline["initial_position_ecef_m"]),
        [4_500_000.0, 500_000.0, 4_500_000.0]
    );
    assert!(vector3(&baseline["position_ecef_m"])
        .iter()
        .all(|value| value.is_finite()));
    assert!(baseline["clock_s"]
        .as_f64()
        .expect("RTKLIB receiver clock")
        .is_finite());
    let input_satellites: Vec<_> = baseline["input_satellites"]
        .as_array()
        .expect("RTKLIB input satellite identifiers")
        .iter()
        .map(|value| value.as_str().expect("satellite identifier"))
        .collect();
    assert_eq!(
        input_satellites,
        ["G08", "G10", "G16", "G18", "G20", "G21", "G26", "G27"]
    );
    let input_pseudoranges: Vec<_> = baseline["pseudoranges_m"]
        .as_array()
        .expect("RTKLIB input pseudoranges")
        .iter()
        .map(|value| value.as_f64().expect("pseudorange"))
        .collect();
    assert_eq!(
        input_pseudoranges,
        [
            23_825_519.844459895,
            22_717_690.10174763,
            20_478_653.376262885,
            21_768_335.23365917,
            21_248_327.738292538,
            20_808_709.800933376,
            21_126_481.58786735,
            21_341_367.541037586,
        ]
    );
    let used_satellites: Vec<_> = baseline["used_satellites"]
        .as_array()
        .expect("RTKLIB used satellites")
        .iter()
        .map(|value| value.as_str().expect("satellite identifier"))
        .collect();
    assert_eq!(used_satellites, input_satellites);
    assert_eq!(baseline["message"], "");
}

fn variance_products(document: &Value) -> &[Value] {
    document["pephpos_variance"]["products"]
        .as_array()
        .expect("RTKLIB variance products")
}

fn variance_query(row: &Value) -> ExactEpochQuery {
    let whole = row["epoch_whole_j2000_s"].as_i64().expect("whole seconds");
    let fraction = f64::from_bits(hex_bits(&row["epoch_fraction_s_bits"]));
    ExactEpoch::new(whole, 0)
        .unwrap()
        .query()
        .checked_add_binary_seconds(fraction)
        .unwrap()
}

/// `vare + varc` where `pephpos` returns a state: the `var` `peph2pos`
/// returns wherever it also returns one.
fn rtklib_variance(row: &Value) -> Option<f64> {
    if row["pephpos_status"] == 0 {
        assert_eq!(row["peph2pos_status"], 0);
        return None;
    }
    let variance = f64::from_bits(hex_bits(&row["vare_m2_bits"]))
        + f64::from_bits(hex_bits(&row["varc_m2_bits"]));
    if row["peph2pos_status"] == 1 {
        assert_eq!(variance.to_bits(), hex_bits(&row["var_m2_bits"]));
    }
    Some(variance)
}

#[test]
fn rtklib_variance_rows_name_their_products() {
    let document = oracle();
    assert_fixture_provenance(&document);
    let products = variance_products(&document);
    let names: Vec<_> = products
        .iter()
        .map(|product| product["fixture"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3",
            "sp3/trimmed_go_static.sp3",
            "sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3",
            "sp3/go_static_accuracy_a.sp3",
            "sp3/go_static_accuracy_b.sp3",
            "sp3/go_static_accuracy_c.sp3",
            "sp3/go_static_accuracy_d.sp3",
        ]
    );
    for product in products {
        let name = product["fixture"].as_str().unwrap();
        let bytes = fixture_bytes(&format!("tests/fixtures/{name}"));
        assert_eq!(product["sha256"], sha256_hex(&bytes), "{name}");
        let source = Sp3::parse(&bytes).unwrap();
        assert_eq!(
            product["epochs"].as_u64(),
            Some(source.epochs_j2000_seconds().len() as u64),
            "{name}"
        );
        let rows = product["rows"].as_array().unwrap();
        assert!(!rows.is_empty(), "{name}");
        for row in rows {
            let offset = f64::from_bits(hex_bits(&row["offset_s_bits"]));
            let beyond = offset.abs() > 900.0;
            assert_eq!(row["pephpos_status"] == 0, beyond, "{name} {row}");
            rtklib_variance(row);
        }
    }
    let outage = &document["pephpos_variance"];
    assert_eq!(
        outage["outage_sha256"],
        sha256_hex(&fixture_bytes(&format!(
            "tests/fixtures/{}",
            outage["outage_fixture"].as_str().unwrap()
        )))
    );
}

#[test]
fn default_sp3_ephemeris_variance_matches_rtklib_peph2pos() {
    let document = oracle();
    for product in variance_products(&document) {
        let name = product["fixture"].as_str().unwrap();
        let source = sp3(&format!("tests/fixtures/{name}"));
        let cached = PreciseEphemerisInterpolant::from_sp3(&source);
        let mapped = MmapPreciseEphemerisInterpolant::from_vec(
            cached
                .to_mmap_store_bytes()
                .expect("serialize product store"),
        )
        .expect("open product store");
        let product_store = MmapPreciseEphemerisInterpolant::from_vec(
            source
                .precise_interpolant_store_bytes()
                .expect("serialize product store"),
        )
        .expect("open product store");
        for row in product["rows"].as_array().unwrap() {
            let satellite = satellite_id(&row["id"]);
            let query = variance_query(row);
            let Some(expected) = rtklib_variance(row) else {
                assert!(source.position_at_epoch_query(satellite, &query).is_err());
                continue;
            };
            let sources: [(&str, &dyn EphemerisSource); 4] = [
                ("Sp3", &source),
                ("from_sp3", &cached),
                ("store", &mapped),
                ("product store", &product_store),
            ];
            for (label, source) in sources {
                assert_eq!(
                    source
                        .ephemeris_variance_at_epoch_query(satellite, &query, &query)
                        .to_bits(),
                    expected.to_bits(),
                    "{label} {name} {row}"
                );
            }
        }
    }
}

#[test]
fn default_sp3_ephemeris_variance_beside_an_outage_matches_the_rtklib_arc() {
    let document = oracle();
    let variance = &document["pephpos_variance"];
    let source = sp3(&format!(
        "tests/fixtures/{}",
        variance["outage_fixture"].as_str().unwrap()
    ));
    let cached = PreciseEphemerisInterpolant::from_sp3(&source);
    let mapped = MmapPreciseEphemerisInterpolant::from_vec(
        cached
            .to_mmap_store_bytes()
            .expect("serialize outage store"),
    )
    .expect("open outage store");
    let rows = variance["first_arc"].as_array().unwrap();
    assert_eq!(rows.len(), 7);
    for row in rows {
        let satellite = satellite_id(&row["id"]);
        let query = variance_query(row);
        let expected = rtklib_variance(row).expect("RTKLIB arc variance");
        source.position_at_epoch_query(satellite, &query).unwrap();
        let sources: [(&str, &dyn EphemerisSource); 3] =
            [("Sp3", &source), ("from_sp3", &cached), ("store", &mapped)];
        for (label, source) in sources {
            assert_eq!(
                source
                    .ephemeris_variance_at_epoch_query(satellite, &query, &query)
                    .to_bits(),
                expected.to_bits(),
                "{label} {row}"
            );
        }
    }
}

#[test]
fn default_static_transmit_state_variance_matches_rtklib_peph2pos() {
    let document = oracle();
    let rows = document["go_fixture_static"]["sp3_tx_states"]
        .as_array()
        .unwrap();
    let source = sp3(STATIC_SP3);
    let receive = ExactEpoch::from_j2000_seconds(646_272_000.0)
        .unwrap()
        .query();
    for row in rows {
        let satellite = satellite_id(&row["id"]);
        let whole = row["transmit_epoch_whole_j2000_s"].as_i64().unwrap();
        let fraction = f64::from_bits(hex_bits(&row["transmit_epoch_fraction_s_bits"]));
        let transmit = ExactEpoch::new(whole, 0)
            .unwrap()
            .query()
            .checked_add_binary_seconds(fraction)
            .unwrap();
        assert_eq!(
            source
                .ephemeris_variance_at_epoch_query(satellite, &transmit, &receive)
                .to_bits(),
            hex_bits(&row["variance_m2_bits"]),
            "{satellite}"
        );
    }
}
