use serde_json::Value;
use trust_region_least_squares::trf::{
    compute_jac_scale_with_layout, jacobian_2point, trf_no_bounds_with_options, HostNumerics,
    JacobianLayout, ResidualFn, TrfOptions, TrustRegionSubproblem, XScale,
};
use trust_region_least_squares::NetlibNumerics;

#[path = "support/solve_result.rs"]
mod solve_result;
use solve_result::{assert_bits, assert_result, assert_slice, bits, bits_vec};

fn cases() -> Vec<Value> {
    let document: Value =
        serde_json::from_str(include_str!("fixtures/trf_dimensions.json")).unwrap();
    assert_eq!(document["reference"]["lapack"], "3.12.1");
    assert_eq!(document["reference"]["blas"], "netlib");
    document["cases"].as_array().unwrap().clone()
}

#[test]
fn scipy_thin_svd_dimensions_are_bit_exact() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let m = case["m"].as_u64().unwrap() as usize;
        let n = case["n"].as_u64().unwrap() as usize;
        let a = bits_vec(&case["a"]);
        let (u, s, vt) = NetlibNumerics.svd(&a, m, n).unwrap();
        for (field, got) in [("s", s), ("u", u), ("vt", vt)] {
            assert_slice(
                &format!("{name} {field}"),
                &got,
                &bits_vec(&case["svd"][field]),
            );
        }
    }
}

#[test]
fn scipy_trf_dimensions_are_bit_exact() {
    for case in cases()
        .into_iter()
        .filter(|case| case.get("result").is_some())
    {
        let name = case["name"].as_str().unwrap();
        let m = case["m"].as_u64().unwrap() as usize;
        let n = case["n"].as_u64().unwrap() as usize;
        let a = bits_vec(&case["a"]);
        let b = bits_vec(&case["b"]);
        let x0 = bits_vec(&case["x0"]);
        let residual = |x: &[f64], out: &mut Vec<f64>| {
            out.clear();
            out.extend(a.chunks_exact(n).zip(&b).map(|(row, target)| {
                let value = row.iter().zip(x).fold(0.0, |sum, (a, x)| sum + a * x);
                value - target
            }));
        };
        let two_point = case["jacobian"] == "2-point";
        let layout = if two_point {
            JacobianLayout::ColumnMajor
        } else {
            JacobianLayout::RowMajor
        };
        let mut fun = residual;
        let mut jac = |x: &[f64], f0: &[f64], out: &mut Vec<f64>| {
            if two_point {
                let mut residual = residual;
                let mut scratch = Vec::new();
                jacobian_2point(
                    &mut residual as &mut ResidualFn<'_>,
                    x,
                    f0,
                    out,
                    &mut scratch,
                )
                .unwrap();
            } else {
                out.clear();
                out.extend_from_slice(&a);
            }
        };
        let x_scale = if case["x_scale"] == "jac" {
            let (scale, inv) = compute_jac_scale_with_layout(&a, m, n, layout, None).unwrap();
            assert_slice(name, &scale, &bits_vec(&case["scale"]));
            assert_slice(name, &inv, &bits_vec(&case["scale_inv"]));
            XScale::Jac
        } else {
            XScale::Unit
        };
        let options = TrfOptions {
            x_scale,
            max_nfev: Some(case["max_nfev"].as_u64().unwrap() as usize),
            ..TrfOptions::default()
        }
        .with_subproblem(TrustRegionSubproblem::SciPy);
        let result =
            trf_no_bounds_with_options(&mut fun, &mut jac, &x0, &NetlibNumerics, &options, layout)
                .unwrap();
        assert_result(name, &result, &case["result"]);
    }
}

fn blocked() -> Value {
    let document: Value = serde_json::from_str(include_str!("fixtures/trf_blocked.json")).unwrap();
    assert_eq!(document["reference"]["lapack"], "3.12.1");
    assert_eq!(document["reference"]["blas"], "netlib");
    document
}

/// The generator's matrix, `((7919 i + 104729 j + 31337 i j + 13 i^2) mod 2039 - 1019) / 1024`.
fn formula_matrix(m: usize, n: usize) -> Vec<f64> {
    let mut a = Vec::with_capacity(m * n);
    for i in 0..m as i64 {
        for j in 0..n as i64 {
            let value = (i * 7919 + j * 104729 + i * j * 31337 + i * i * 13) % 2039 - 1019;
            a.push(value as f64 / 1024.0);
        }
    }
    a
}

/// FNV-1a over the row-major binary64 words.
fn fingerprint(values: &[f64]) -> String {
    let hash = values
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
            (hash ^ value.to_bits()).wrapping_mul(0x0100_0000_01b3)
        });
    format!("0x{hash:016x}")
}

#[test]
fn scipy_blocked_thin_svd_is_bit_exact() {
    for case in blocked()["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let m = case["m"].as_u64().unwrap() as usize;
        let n = case["n"].as_u64().unwrap() as usize;
        let (u, s, vt) = NetlibNumerics.svd(&formula_matrix(m, n), m, n).unwrap();
        assert_slice(&format!("{name} s"), &s, &bits_vec(&case["s"]));
        assert_eq!(fingerprint(&u), case["u_fingerprint"], "{name} u");
        assert_eq!(fingerprint(&vt), case["vt_fingerprint"], "{name} vt");
    }
}

#[test]
fn overflowed_column_norm_matches_mpmath() {
    let case = &blocked()["overflow_scale"];
    let m = case["m"].as_u64().unwrap() as usize;
    let n = case["n"].as_u64().unwrap() as usize;
    let a = bits_vec(&case["a"]);
    let exact = bits(&case["norm"]);
    for (layout, numpy) in [
        (JacobianLayout::RowMajor, "row_major_scale_inv"),
        (JacobianLayout::ColumnMajor, "column_major_scale_inv"),
    ] {
        let (_, scale_inv) = compute_jac_scale_with_layout(&a, m, n, layout, None).unwrap();
        // NumPy's sum of squares overflows in the first column. The second
        // column keeps NumPy's reduction.
        let numpy = bits_vec(&case[numpy]);
        assert!(numpy[0].is_infinite());
        assert_bits("finite column norm", scale_inv[1], numpy[1]);
        // Each of the m - 1 hypotenuses after the first exact one has one
        // rounding error below 2u, and the norm propagates earlier relative
        // errors without growth. The nearest binary64 adds u.
        let bound = (2.0 * (m - 1) as f64 + 1.0) * f64::EPSILON / 2.0;
        assert!(
            (scale_inv[0] - exact).abs() <= bound * exact,
            "{layout:?}: {} differs from {exact:e}",
            scale_inv[0]
        );
    }
}
