use serde_json::Value;
use sidereon_core::positioning::ReceiverSolution;

pub fn broadcast_oracle() -> Value {
    let fixture: Value =
        serde_json::from_str(include_str!("../fixtures/spp_trf_solution.json")).unwrap();
    let provenance = &fixture["provenance"];
    assert_eq!(provenance["numpy"], "2.5.5");
    assert_eq!(provenance["scipy"], "1.18.0");
    assert_eq!(provenance["mpmath"], "1.4.1");
    for routine in ["numpy_blas", "numpy_lapack", "scipy_blas", "scipy_lapack"] {
        let config = &provenance["blas_lapack"][routine];
        assert_eq!(config["backend"], "NETLIB");
        assert_eq!(config["lapack"], "3.12.1");
        assert!(config["library"]
            .as_str()
            .unwrap()
            .starts_with("libflexiblas.so"));
        assert!(config["version"].is_string());
    }
    let chi_square = &provenance["chi_square"];
    assert_eq!(chi_square["scipy_version"], "1.18.0");
    assert_eq!(
        chi_square["xsf_revision"],
        "f7b85f505a94fd398024478d2e747b01dd2d7a6d"
    );
    let chi_flags: Vec<_> = chi_square["compiler_flags"]
        .as_array()
        .unwrap()
        .iter()
        .map(|flag| flag.as_str().unwrap())
        .collect();
    assert!(chi_flags.contains(&"-ffp-contract=off"));
    assert!(chi_flags.contains(&"-fno-fast-math"));
    assert!(chi_flags.contains(&"-fno-builtin"));
    assert_eq!(
        provenance["broadcast"]["rtklib_revision"],
        "968da9a5791bed08767758409664a317cd90a302"
    );
    let broadcast_cflags = provenance["broadcast"]["cflags"].as_str().unwrap();
    assert!(broadcast_cflags.contains("-ffp-contract=off"));
    assert!(broadcast_cflags.contains("-fno-fast-math"));
    assert!(broadcast_cflags.contains("-include portable-math/math.h"));
    // The measurement terms (geodist, satazel, ionocorr, tropcorr, tropmapf and
    // varerr) come from RTKLIB demo5, and the receiver's geodetic position from
    // Skyfield.
    let measurement = &provenance["measurement"];
    assert_eq!(
        measurement["rtklib_revision"],
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74"
    );
    let measurement_cflags = measurement["cflags"].as_str().unwrap();
    assert!(measurement_cflags.contains("-ffp-contract=off"));
    assert!(measurement_cflags.contains("-fno-fast-math"));
    assert!(measurement_cflags.contains("-include portable-math/math.h"));
    assert_eq!(
        measurement["geodetic"],
        "Skyfield 1.54 wgs84.geographic_position_of"
    );
    assert_eq!(provenance["portable_math_shim"]["libm_version"], "0.2.16");
    assert!(!provenance["portable_math_shim"]["intercepted_functions"]
        .as_object()
        .unwrap()
        .is_empty());
    fixture["broadcast"].clone()
}

pub fn assert_value_bits(actual: f64, expected: &Value, field: &str) {
    let expected = fixture_float(expected);
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{field}: {actual:.17e} != {expected:.17e}"
    );
}

pub fn fixture_float(value: &Value) -> f64 {
    f64::from_bits(
        u64::from_str_radix(value.as_str().unwrap().strip_prefix("0x").unwrap(), 16).unwrap(),
    )
}

pub fn assert_solution_bits(solution: &ReceiverSolution, expected: &Value) {
    for (field, actual) in [
        ("position_m", solution.position.as_array().as_slice()),
        ("residuals_m", solution.residuals_m.as_slice()),
        ("variances_m2", solution.pseudorange_variances_m2.as_slice()),
    ] {
        let expected = expected[field].as_array().unwrap();
        assert_eq!(actual.len(), expected.len(), "{field}");
        for (index, (&actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_value_bits(actual, expected, &format!("{field}[{index}]"));
        }
    }
    let clocks = expected["clocks_s"].as_object().unwrap();
    assert_eq!(solution.system_clocks_s.len(), clocks.len());
    for &(system, clock) in &solution.system_clocks_s {
        let system = system.letter().to_string();
        assert_value_bits(clock, &clocks[&system], &format!("{system} clock"));
    }
    assert_value_bits(
        solution.rx_clock_s,
        &clocks[&solution.system_clocks_s[0].0.letter().to_string()],
        "reference clock",
    );
    assert_eq!(solution.metadata.iterations as u64, expected["iterations"]);
    let used: Vec<_> = solution.used_sats.iter().map(ToString::to_string).collect();
    assert_eq!(serde_json::json!(used), expected["used"]);
}
