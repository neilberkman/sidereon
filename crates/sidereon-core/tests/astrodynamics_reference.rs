use serde_json::Value;
use sidereon_core::astro::{
    angles::{angular_separation, angular_separation_coords, position_angle},
    atmosphere::{gtd7, gtd7d, nrlmsise00, Flags, NrlmsiseInput},
    observation::parallactic_angle_deg,
    spk::Spk,
};

fn bits(word: &str) -> u64 {
    u64::from_str_radix(word.trim_start_matches("0x"), 16).unwrap()
}

fn json_bits(word: &Value) -> u64 {
    bits(word.as_str().unwrap())
}

fn exact(label: &str, case: usize, got: &[f64], expected: impl ExactSizeIterator<Item = u64>) {
    assert_eq!(got.len(), expected.len(), "{label}, case {case}");
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        let actual = got.to_bits();
        assert_eq!(actual, expected, "{label}, case {case}, component {index}");
    }
}

/// Maximum ULP difference allowed against the Fortran reference on atmosphere
/// components that pass through the cubic spline, returning `0` (exact
/// `to_bits` identity) everywhere the spline is not invoked.
///
/// The cubic spline agrees with 60-digit arithmetic to <= 0.7 ULP in evaluation
/// and <= 1.5 ULP in integration. Below `ZA = 123.435` km, hydrostatic
/// integration scales spline-integral ULP differences by `|gamm * integral|`
/// (up to ~15 for Ar across stacked spline layers), giving up to 17 ULP
/// (`3.4e-15` relative) on densities and up to 2 ULP on local temperature
/// `t[1]`. Between `ZA` and each species' turbopause cutoff `ALTL` (when switch
/// 15 is active), reference densities evaluate the spline at `95..105` km,
/// giving up to 3 ULP on affected densities; exospheric temperature `t[0]`, all
/// outputs above `450` km, and `t[1]` / anomalous oxygen at `alt >= ZA` never
/// touch the spline and remain bit-for-bit exact.
fn atmosphere_spline_ulp_bound(alt: f64, sw15: i32, component: usize) -> u64 {
    const ZA_KM: f64 = 123.435;
    const SPECIES_CUTOFF_KM: [f64; 8] = [
        200.0, // d[0] He
        300.0, // d[1] O
        160.0, // d[2] N2
        250.0, // d[3] O2
        240.0, // d[4] Ar
        450.0, // d[5] total mass density
        320.0, // d[6] H
        450.0, // d[7] N
    ];
    match component {
        9 => 0,
        10 => u64::from(alt < ZA_KM) * 4,
        8 => u64::from(alt < ZA_KM) * 20,
        0..=7 => {
            if alt < ZA_KM {
                20
            } else if sw15 != 0 && alt <= SPECIES_CUTOFF_KM[component] {
                4
            } else {
                0
            }
        }
        _ => unreachable!(),
    }
}

fn check_atmosphere_bits(
    label: &str,
    case: usize,
    alt: f64,
    sw15: i32,
    got: &[f64],
    expected: impl ExactSizeIterator<Item = u64>,
) {
    assert_eq!(got.len(), expected.len(), "{label}, case {case}");
    for (index, (&actual_f, expected_bits)) in got.iter().zip(expected).enumerate() {
        let actual_bits = actual_f.to_bits();
        let max_ulp = atmosphere_spline_ulp_bound(alt, sw15, index);
        if max_ulp == 0 {
            assert_eq!(
                actual_bits, expected_bits,
                "{label}, case {case} (alt={alt}), component {index}"
            );
        } else {
            let expected_f = f64::from_bits(expected_bits);
            assert_eq!(
                actual_f.is_sign_positive(),
                expected_f.is_sign_positive(),
                "{label}, case {case} (alt={alt}), component {index} sign mismatch"
            );
            let ulp = actual_bits.abs_diff(expected_bits);
            assert!(
                ulp <= max_ulp,
                "{label}, case {case} (alt={alt}), component {index}: {ulp} ULP > {max_ulp} (got {actual_f:.17e}, expected {expected_f:.17e})"
            );
            if expected_f != 0.0 {
                let rel = (actual_f - expected_f).abs() / expected_f.abs();
                assert!(
                    rel <= 4.0e-15,
                    "{label}, case {case} (alt={alt}), component {index}: rel {rel:.3e} > 4e-15"
                );
            }
        }
    }
}

#[test]
fn atmosphere_matches_nrlmsise00() {
    let rows = include_str!("fixtures/astrodynamics/nrlmsise00.bits");
    for (case, row) in rows
        .lines()
        .filter(|line| !line.starts_with('#'))
        .enumerate()
    {
        let fields: Vec<_> = row.split_whitespace().collect();
        let (sw_override, fields) = match fields[0] {
            "15-off" => {
                assert_eq!(fields[1], "nonfinite");
                assert_ne!(bits(fields[2]), bits(fields[3 + 18 + 2]));
                (Some((15usize, 0i32)), &fields[3..])
            }
            "32.5-join" => {
                assert_eq!(fields[1], "nonfinite");
                (None, &fields[2..])
            }
            "sw" => {
                let idx: usize = fields[1].parse().unwrap();
                let val: i32 = fields[2].parse().unwrap();
                (Some((idx, val)), &fields[3..])
            }
            _ => (None, fields.as_slice()),
        };
        let f = |i: usize| fields[i].parse::<f64>().unwrap();
        let history = (fields[11] != "-").then(|| std::array::from_fn(|i| f(11 + i)));
        let input = NrlmsiseInput {
            year: 0,
            doy: fields[2].parse().unwrap(),
            sec: f(3),
            alt: f(4),
            g_lat: f(5),
            g_long: f(6),
            lst: f(7),
            f107a: f(8),
            f107: f(9),
            ap: f(10),
            ap_array: history,
        };
        let mut switches = [1; 24];
        switches[0] = fields[0].parse().unwrap();
        switches[9] = if history.is_some() { -1 } else { 1 };
        if let Some((idx, val)) = sw_override {
            switches[idx] = val;
        }
        let flags = Flags::new(switches);
        let custom_switches = sw_override.is_some() || history.is_some();
        let (label, output) = match (fields[0], fields[1]) {
            ("0", "0") => ("gtd7", gtd7(&input, &flags)),
            ("0", "1") => ("gtd7d", gtd7d(&input, &flags)),
            ("1", "1") if custom_switches => ("gtd7d", gtd7d(&input, &flags)),
            ("1", "1") => ("nrlmsise00", nrlmsise00(&input)),
            modes => panic!("invalid switches {modes:?}"),
        };
        let output = output.unwrap();
        let actual: Vec<_> = output.d.into_iter().chain(output.t).collect();
        assert_eq!(fields.len(), 18 + actual.len());
        check_atmosphere_bits(
            label,
            case,
            input.alt,
            switches[15],
            &actual,
            fields[18..].iter().map(|word| bits(word)),
        );
    }
}

#[test]
fn sky_angles_match_erfa() {
    let rows = include_str!("fixtures/astrodynamics/angles.bits");
    for (case, row) in rows
        .lines()
        .filter(|line| !line.starts_with('#'))
        .enumerate()
    {
        let fields: Vec<_> = row.split_whitespace().collect();
        let f = |i: usize| fields[i].parse::<f64>().unwrap();
        match fields[0] {
            "s" => {
                let a = (f(1), f(2));
                let b = (f(3), f(4));
                exact(
                    "angular_separation_coords",
                    case,
                    &[angular_separation_coords(a, b).unwrap()],
                    std::iter::once(bits(fields[5])),
                );
                exact(
                    "position_angle",
                    case,
                    &[position_angle(a, b).unwrap()],
                    std::iter::once(bits(fields[6])),
                );
            }
            "v" => exact(
                "angular_separation",
                case,
                &[angular_separation([f(1), f(2), f(3)], [f(4), f(5), f(6)]).unwrap()],
                std::iter::once(bits(fields[7])),
            ),
            "p" => exact(
                "parallactic_angle_deg",
                case,
                &[parallactic_angle_deg(f(1), f(2), f(3)).unwrap()],
                std::iter::once(bits(fields[4])),
            ),
            kind => panic!("invalid angle case {kind}"),
        }
    }
}

#[test]
fn type21_matches_cspice() {
    let data: Value =
        serde_json::from_str(include_str!("fixtures/astrodynamics/type21_cspice.json")).unwrap();
    let kernel = Spk::from_bytes(include_bytes!("fixtures/spk/horizons_eros_type21.bsp")).unwrap();
    let segments = kernel.segments();
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].data_type, 21);
    assert_eq!(segments[0].target, 20000433);
    assert_eq!(segments[0].center, 10);
    let cases = data["cases"].as_array().unwrap();
    let join = json_bits(&data["internal_record_epoch_bits"]);
    assert_eq!(
        cases[cases.len() - 3..]
            .iter()
            .map(|row| json_bits(&row["et_bits"]))
            .collect::<Vec<_>>(),
        [join - 1, join, join + 1]
    );
    for (case, row) in cases.iter().enumerate() {
        let et = f64::from_bits(json_bits(&row["et_bits"]));
        let state = kernel.spk_state(20000433, 10, et).unwrap();
        let expected = row["state_bits"].as_array().unwrap();
        exact(
            "type21_position",
            case,
            &state.position_km,
            expected[..3].iter().map(json_bits),
        );
        exact(
            "type21_velocity",
            case,
            &state.velocity_km_s,
            expected[3..].iter().map(json_bits),
        );
    }
}

fn vector(json: &Value) -> [f64; 3] {
    std::array::from_fn(|axis| json[axis].as_f64().unwrap())
}

fn vallado() -> Value {
    serde_json::from_str(include_str!("fixtures/astrodynamics/vallado.json")).unwrap()
}

#[test]
fn gibbs_methods_match_vallado() {
    use sidereon_core::astro::iod::{gibbs, hgibbs};

    let data = vallado();
    for name in ["gibbs", "hgibbs"] {
        for (case, row) in data[name].as_array().unwrap().iter().enumerate() {
            let [r1, r2, r3] = std::array::from_fn(|i| vector(&row["positions"][i]));
            let result = if name == "gibbs" {
                gibbs(&r1, &r2, &r3)
            } else {
                let [t1, t2, t3] = vector(&row["jd"]);
                hgibbs(&r1, &r2, &r3, t1, t2, t3)
            };
            let (velocity, theta12, theta23, copa) = result.unwrap();
            exact(
                name,
                case,
                &[
                    velocity[0],
                    velocity[1],
                    velocity[2],
                    theta12,
                    theta23,
                    copa,
                ],
                row["output"].as_array().unwrap().iter().map(json_bits),
            );
        }
    }
}

#[test]
fn gauss_angles_match_vallado() {
    use sidereon_core::astro::iod::gauss_angles;

    for (case, row) in vallado()["gauss"].as_array().unwrap().iter().enumerate() {
        let (position, velocity) = gauss_angles(
            &vector(&row["decl"]),
            &vector(&row["rtasc"]),
            &vector(&row["jd"]),
            &vector(&row["jdf"]),
            &std::array::from_fn(|i| vector(&row["site"][i])),
        )
        .unwrap();
        let output = row["output"].as_array().unwrap();
        exact(
            "gauss_position",
            case,
            &position,
            output[..3].iter().map(json_bits),
        );
        exact(
            "gauss_velocity",
            case,
            &velocity,
            output[3..].iter().map(json_bits),
        );
    }
}

#[test]
fn battin_matches_vallado() {
    use sidereon_core::astro::lambert::{battin, DirectionOfEnergy, DirectionOfMotion};

    for (case, row) in vallado()["battin"].as_array().unwrap().iter().enumerate() {
        let motion = if row["direction"] == "SHORT" {
            DirectionOfMotion::Short
        } else {
            DirectionOfMotion::Long
        };
        let energy = if row["energy"] == "HIGH" {
            DirectionOfEnergy::High
        } else {
            DirectionOfEnergy::Low
        };
        let (first, last) = battin(
            &vector(&row["r1"]),
            &vector(&row["r2"]),
            &vector(&row["v1"]),
            motion,
            energy,
            i32::try_from(row["revolutions"].as_i64().unwrap()).unwrap(),
            row["seconds"].as_f64().unwrap(),
        )
        .unwrap();
        let output = row["output"].as_array().unwrap();
        exact(
            "battin_start",
            case,
            &first,
            output[..3].iter().map(json_bits),
        );
        exact("battin_end", case, &last, output[3..].iter().map(json_bits));
    }
}
