use serde_json::Value;
use sidereon_core::astro::{
    angles::{angular_separation, angular_separation_coords, position_angle},
    atmosphere::{
        gtd7, gtd7d, local_solar_time, nrlmsise00, nrlmsise00_with_lst, AtmosphereError, Flags,
        NrlmsiseInput,
    },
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

/// Every output of every row equals the Fortran bit for bit, negative densities
/// included. Rows with a result that is not finite are refused with an error.
#[test]
fn atmosphere_matches_nrlmsise00() {
    let rows = include_str!("fixtures/astrodynamics/nrlmsise00.bits");
    let (mut generated, mut refused) = (0, 0);
    let (mut negative_oxygen, mut negative_total) = (0, 0);
    let mut negative_temperature = 0;
    for (case, row) in rows
        .lines()
        .filter(|line| !line.starts_with('#'))
        .enumerate()
    {
        let fields: Vec<_> = row.split_whitespace().collect();
        let mut switches = [1; 24];
        let fields = match fields[0] {
            // Warm Fortran values where a first call reads an unset value.
            "15-off" => {
                assert_eq!(fields[1], "nonfinite");
                assert_ne!(bits(fields[2]), bits(fields[3 + 18 + 2]));
                switches[15] = 0;
                &fields[3..]
            }
            "32.5-join" => {
                assert_eq!(fields[1], "nonfinite");
                &fields[2..]
            }
            "lst-1000" => {
                assert_ne!(bits(fields[1]), bits(fields[2 + 18 + 10]));
                &fields[2..]
            }
            "sw" => {
                switches[fields[1].parse::<usize>().unwrap()] = fields[2].parse().unwrap();
                &fields[3..]
            }
            "switches" => {
                let values: Vec<i32> = fields[1].split(',').map(|v| v.parse().unwrap()).collect();
                switches[1..].copy_from_slice(&values);
                generated += 1;
                &fields[2..]
            }
            _ => fields.as_slice(),
        };
        let f = |i: usize| fields[i].parse::<f64>().unwrap();
        let history = (fields[11] != "-").then(|| std::array::from_fn(|i| f(11 + i)));
        if history.is_some() && switches[9] == 1 {
            switches[9] = -1;
        }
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
        switches[0] = fields[0].parse().unwrap();
        let flags = Flags::new(switches);
        let mut outputs = match fields[1] {
            "0" => vec![("gtd7", gtd7(&input, &flags))],
            "1" => vec![("gtd7d", gtd7d(&input, &flags))],
            mode => panic!("invalid mode {mode}"),
        };
        // `nrlmsise00` is `gtd7d` in metric units with every switch on.
        if switches == [1; 24] && fields[1] == "1" {
            outputs.push(("nrlmsise00", nrlmsise00(&input)));
            outputs.push((
                "nrlmsise00_with_lst",
                nrlmsise00_with_lst(&input, Some(input.lst)),
            ));
        }

        let expected: Vec<f64> = fields[18..]
            .iter()
            .map(|word| f64::from_bits(bits(word)))
            .collect();
        assert_eq!(expected.len(), 11);
        let valid = expected.iter().all(|v| v.is_finite());
        refused += usize::from(!valid);
        negative_oxygen += usize::from(valid && expected[8] < 0.0);
        negative_total += usize::from(valid && expected[5] < 0.0);
        for (label, output) in outputs {
            if valid {
                let output = output.unwrap();
                let actual: Vec<_> = output.d.into_iter().chain(output.t).collect();
                exact(label, case, &actual, expected.iter().map(|v| v.to_bits()));
            } else {
                let Err(AtmosphereError::OutOfDomain(reason)) = output else {
                    panic!("{label}, case {case}: {output:?}");
                };
                // The local temperature of the Fortran tells the cause.
                if expected[10] <= 0.0 {
                    assert!(
                        reason.starts_with("model temperature not positive"),
                        "{label}, case {case}: {reason}"
                    );
                    negative_temperature += 1;
                } else {
                    assert_eq!(reason, "model output", "{label}, case {case}");
                }
            }
        }
    }
    assert_eq!(generated, 2000);
    assert!(refused >= 11);
    assert!(negative_oxygen >= 21);
    assert!(negative_total >= 2);
    assert!(negative_temperature > 0);
}

/// A derived local solar time gives the model at that time.
#[test]
fn atmosphere_with_derived_local_time_matches_explicit_time() {
    for step in 0..200 {
        let step = f64::from(step);
        let mut input = NrlmsiseInput {
            year: 0,
            doy: 172,
            sec: 431.7 * step,
            alt: 4.9 * step,
            g_lat: 60.0,
            g_long: 1.7 * step - 180.0,
            lst: 0.0,
            f107a: 150.0,
            f107: 150.0,
            ap: 4.0,
            ap_array: None,
        };
        let derived = nrlmsise00_with_lst(&input, None).unwrap();
        input.lst = local_solar_time(input.sec, input.g_long);
        assert_eq!(derived, nrlmsise00(&input).unwrap());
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
