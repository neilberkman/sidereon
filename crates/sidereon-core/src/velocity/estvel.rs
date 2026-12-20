//! RTKLIB demo5 Doppler residuals and receiver velocity iteration.

use super::{
    assemble_solution, ensure_no_duplicates, validate_observations, velocity_state_covariance,
    DopplerEarthRotation, VelocityError, VelocityObservation, VelocitySolution,
};
use crate::astro::math::dyadic::scale_exact;
use crate::astro::math::linear::{mat4_vec4, rtklib_lsq_with_inverse};
use crate::astro::math::vec3;
use crate::constants::{C_M_S, OMEGA_E_DOT_RAD_S};
use crate::dop::ecef_to_enu_rotation;
use crate::estimation::substrate::frames::{rtklib_ecef2pos, rtklib_range_and_los, rtklib_satazel};
use crate::geometry::range::sagnac_range_rate_first_order;
use crate::id::GnssSatelliteId;
use num_bigint::BigInt;

const STEP_TOLERANCE_M_S: f64 = 1e-6;
const OUT_OF_RANGE: VelocityError = VelocityError::InvalidInput {
    field: "velocity solution",
    reason: "out of range",
};

struct DopplerRow {
    sat: GnssSatelliteId,
    position: [f64; 3],
    velocity: [f64; 3],
    direction: [f64; 3],
    measured: f64,
    clock_rate: f64,
    sigma: f64,
}

impl DopplerRow {
    fn new(
        observation: &VelocityObservation,
        position: [f64; 3],
        velocity: [f64; 3],
        [az, el]: [f64; 2],
        rotation: &[[f64; 3]; 3],
    ) -> Result<Option<Self>, VelocityError> {
        let sat = observation.satellite_id;
        let freq = observation.carrier_hz;
        // sat2freq returns zero when the signal has no known carrier.
        if freq == 0.0 {
            return Ok(None);
        }
        if !(freq.is_finite() && freq > 0.0) {
            return Err(VelocityError::InvalidCarrier { satellite_id: sat });
        }
        // RTKLIB's obsd_t holds Doppler in a float.
        let doppler = observation.value as f32;
        if !doppler.is_finite() {
            return Err(VelocityError::InvalidObservation { satellite_id: sat });
        }
        let [vx, vy, vz] = velocity;
        if doppler == 0.0 || (vz * vz + vy * vy + vx * vx).sqrt() <= 0.0 {
            return Ok(None);
        }
        let measured = -f64::from(doppler) * C_M_S / freq;
        let clock_rate = C_M_S * observation.sat_clock_drift_s_s;
        if !measured.is_finite() {
            return Err(VelocityError::InvalidObservation { satellite_id: sat });
        }
        // resdop recovers ECEF directions by multiplying the local ray by E^T.
        let cos_el = libm::cos(el);
        let enu = [
            libm::sin(az) * cos_el,
            libm::cos(az) * cos_el,
            libm::sin(el),
        ];
        let direction =
            std::array::from_fn(|j| (0..3).fold(0.0, |sum, i| sum + rotation[i][j] * enu[i]));
        Ok(Some(Self {
            sat,
            position,
            velocity,
            direction,
            measured,
            clock_rate,
            sigma: C_M_S / freq, // prcopt_default.err[4] is 1 Hz.
        }))
    }

    fn residual(
        &self,
        receiver: [f64; 3],
        x: [f64; 4],
        earth_rotation: DopplerEarthRotation,
    ) -> f64 {
        let relative = std::array::from_fn(|i| self.velocity[i] - x[i]);
        let rotation = match earth_rotation {
            DopplerEarthRotation::RtklibResdop => {
                OMEGA_E_DOT_RAD_S / C_M_S
                    * (self.velocity[1] * receiver[0] + self.position[1] * x[0]
                        - self.velocity[0] * receiver[1]
                        - self.position[0] * x[1])
            }
            DopplerEarthRotation::RangeDerivative => sagnac_range_rate_first_order(
                self.position,
                self.velocity,
                receiver,
                [x[0], x[1], x[2]],
                OMEGA_E_DOT_RAD_S,
                C_M_S,
            ),
        };
        let rate = vec3::dot3(relative, self.direction) + rotation;
        self.measured - (rate + x[3] - self.clock_rate)
    }

    fn design(&self) -> [f64; 4] {
        let [x, y, z] = self.direction;
        [-x, -y, -z, 1.0].map(|value| value / self.sigma)
    }
}

pub(crate) fn solve_placed_with_earth_rotation(
    observations: &[VelocityObservation],
    receiver: [f64; 3],
    earth_rotation: DopplerEarthRotation,
    satellite: impl Fn(GnssSatelliteId) -> Option<([f64; 3], [f64; 3])>,
) -> Result<VelocitySolution, VelocityError> {
    ensure_no_duplicates(observations)?;
    validate_observations(observations)?;
    let geo = rtklib_ecef2pos(receiver);
    let rotation = ecef_to_enu_rotation(geo.lat_rad, geo.lon_rad);
    let mut rows = Vec::with_capacity(observations.len());
    let mut lines_of_sight = Vec::with_capacity(observations.len());
    for obs in observations {
        let Some((position, velocity)) = satellite(obs.satellite_id) else {
            continue;
        };
        let (_, los) = rtklib_range_and_los(receiver, position);
        let angles = rtklib_satazel(geo, los);
        if let Some(row) = DopplerRow::new(obs, position, velocity, angles, &rotation)? {
            rows.push(row);
            lines_of_sight.push(los);
        }
    }
    if rows.len() < 4 {
        return Err(VelocityError::TooFewSatellites {
            used: rows.len(),
            required: 4,
        });
    }
    let directions = || rows.iter().map(|row| row.direction);
    if !directions().flatten().all(f64::is_finite) {
        return Err(OUT_OF_RANGE);
    }
    if !full_rank(directions()) {
        return Err(VelocityError::SingularGeometry);
    }
    let positions = || rows.iter().map(|row| row.position);
    if !receiver
        .into_iter()
        .chain(positions().flatten())
        .chain(lines_of_sight.iter().flatten().copied())
        .all(f64::is_finite)
    {
        return Err(OUT_OF_RANGE);
    }
    // The offsets use the exact difference of the represented coordinates.
    let receiver_exact = receiver.map(exact_integer);
    let offsets = positions()
        .map(|position| std::array::from_fn(|i| exact_integer(position[i]) - &receiver_exact[i]));
    if !full_rank(lines_of_sight.into_iter()) || !spans_three_dimensions(offsets) {
        return Err(VelocityError::SingularGeometry);
    }
    estvel(receiver, &rows, earth_rotation)
}

fn exact_integer(value: f64) -> BigInt {
    scale_exact(BigInt::from(1), value).expect("finite coordinate")
}

// The clock column is constant before weighting. Subtract the first
// direction and check that the differences span three dimensions. Exact
// binary64 determinants distinguish a plane from a thin tetrahedron even
// when accumulation of H^T H leaves a spurious nonzero pivot.
fn full_rank(mut directions: impl Iterator<Item = [f64; 3]>) -> bool {
    let Some(first) = directions.next() else {
        return false;
    };
    let origin = first.map(exact_integer);
    let differences = directions
        .map(|direction| std::array::from_fn(|i| exact_integer(direction[i]) - &origin[i]));
    spans_three_dimensions(differences)
}

fn spans_three_dimensions(mut vectors: impl Iterator<Item = [BigInt; 3]>) -> bool {
    let nonzero = |v: &[BigInt; 3]| v.iter().any(|x| *x != BigInt::ZERO);
    let Some([x, y, z]) = vectors.find(nonzero) else {
        return false;
    };
    let Some([a, b, c]) = vectors
        .by_ref()
        .map(|[u, v, w]| [&y * &w - &z * &v, &z * &u - &x * &w, &x * &v - &y * &u])
        .find(nonzero)
    else {
        return false;
    };
    vectors.any(|[u, v, w]| &a * u + &b * v + &c * w != BigInt::ZERO)
}

fn range_rate_gain(row: &DopplerRow, inverse: &[[f64; 4]; 4]) -> [f64; 4] {
    mat4_vec4(inverse, &row.design()).map(|v| v / row.sigma)
}
// K maps unit range-rate errors to a single least-squares correction.
// For the unweighted design H, K H = I. The residual also contains R x,
// where R is the velocity derivative of the Earth rotation term. Thus
// x_next = K (y - R x), and the sensitivity obeys J_next = K - K R J.
fn unit_covariance(
    rows: &[DopplerRow],
    gains: &[[f64; 4]],
    steps: usize,
    earth_rotation: DopplerEarthRotation,
) -> [[f64; 4]; 4] {
    let mut feedback = [[0.0; 2]; 4];
    for (row, &gain) in rows.iter().zip(gains) {
        let rate = OMEGA_E_DOT_RAD_S / C_M_S;
        match earth_rotation {
            DopplerEarthRotation::RtklibResdop => {
                for (f, k) in feedback.iter_mut().zip(gain) {
                    f[0] -= k * (rate * row.position[1]);
                    f[1] += k * (rate * row.position[0]);
                }
            }
            DopplerEarthRotation::RangeDerivative => {
                for (f, k) in feedback.iter_mut().zip(gain) {
                    f[0] += k * (rate * row.position[1]);
                    f[1] -= k * (rate * row.position[0]);
                }
            }
        }
    }
    let mut result = [[0.0; 4]; 4];
    for &gain in gains {
        let mut response = gain;
        for _ in 1..steps {
            response = std::array::from_fn(|i| {
                gain[i] + feedback[i][0] * response[0] + feedback[i][1] * response[1]
            });
        }
        for i in 0..4 {
            for j in 0..4 {
                result[i][j] += response[i] * response[j];
            }
        }
    }
    result
}

fn estvel(
    receiver: [f64; 3],
    rows: &[DopplerRow],
    earth_rotation: DopplerEarthRotation,
) -> Result<VelocitySolution, VelocityError> {
    let mut x = [0.0; 4];
    let mut equations = Vec::with_capacity(rows.len());
    for steps in 1..=10 {
        equations.clear();
        equations.extend(rows.iter().map(|row| {
            (
                row.design(),
                row.residual(receiver, x, earth_rotation) / row.sigma,
            )
        }));
        let (dx, inverse) = rtklib_lsq_with_inverse(&equations, 4).map_err(|_| OUT_OF_RANGE)?;
        for i in 0..4 {
            x[i] += dx[i];
        }
        // RTKLIB norm sums from the last component and keeps the stopping step.
        if dx.iter().rev().fold(0.0, |sum, d| sum + d * d).sqrt() < STEP_TOLERANCE_M_S {
            let residuals = rows
                .iter()
                .map(|row| (row.sat, row.residual(receiver, x, earth_rotation)))
                .collect();
            let gains: Vec<_> = rows
                .iter()
                .map(|row| range_rate_gain(row, &inverse))
                .collect();
            let covariance =
                velocity_state_covariance(unit_covariance(rows, &gains, steps, earth_rotation));
            let velocity = [x[0], x[1], x[2]];
            return assemble_solution(
                velocity,
                vec3::norm3(velocity),
                x[3] / C_M_S,
                covariance,
                residuals,
            );
        }
    }
    Err(OUT_OF_RANGE)
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests {
    use super::*;
    use crate::constants::F_L1_HZ;
    use serde_json::Value;

    fn solve_test_geometry(
        receiver: [f64; 3],
        positions: [[f64; 3]; 4],
    ) -> Result<VelocitySolution, VelocityError> {
        let observations = ["G01", "G02", "G03", "G04"].map(|id| VelocityObservation {
            satellite_id: id.parse().unwrap(),
            value: 1e-8,
            carrier_hz: F_L1_HZ,
            sat_clock_drift_s_s: 0.0,
        });
        solve_placed_with_earth_rotation(
            &observations,
            receiver,
            DopplerEarthRotation::RtklibResdop,
            |sat| Some((positions[usize::from(sat.prn) - 1], [1e-8, 0.0, 0.0])),
        )
    }

    #[test]
    fn estvel_rejects_rank_loss_in_rebuilt_directions() {
        let receiver = [6_378_137.0, 0.0, 0.0];
        // Each ray is close enough to zenith for satazel to set azimuth to zero.
        let positions = [
            [26_378_137.0, 0.0, 0.0],
            [26_378_137.0, 1.0, 0.0],
            [26_378_137.0, 0.0, 2.0],
            [26_378_137.0, 3.0, 4.0],
        ];
        let lines_of_sight = positions.map(|sat| rtklib_range_and_los(receiver, sat).1);
        assert!(full_rank(lines_of_sight.into_iter()));
        assert_eq!(
            solve_test_geometry(receiver, positions),
            Err(VelocityError::SingularGeometry)
        );
    }

    #[test]
    fn estvel_rejects_rank_loss_in_original_unit_directions() {
        let receiver = [6_378_137.0, 0.0, 0.0];
        // The offsets have equal lengths and equal y components and span three dimensions.
        let positions = [
            [30_378_137.0, 5e6, 7e6],
            [26_378_137.0, 5e6, 15e6],
            [21_378_137.0, 5e6, -20e6],
            [13_378_137.0, 5e6, -24e6],
        ];
        let lines_of_sight = positions.map(|sat| rtklib_range_and_los(receiver, sat).1);
        assert!(!full_rank(lines_of_sight.into_iter()));

        let geo = rtklib_ecef2pos(receiver);
        let rotation = ecef_to_enu_rotation(geo.lat_rad, geo.lon_rad);
        let observation = VelocityObservation {
            satellite_id: "G01".parse().unwrap(),
            value: 1e-8,
            carrier_hz: F_L1_HZ,
            sat_clock_drift_s_s: 0.0,
        };
        let rebuilt = positions
            .into_iter()
            .zip(lines_of_sight)
            .map(|(position, los)| {
                let angles = rtklib_satazel(geo, los);
                DopplerRow::new(&observation, position, [1e-8, 0.0, 0.0], angles, &rotation)
                    .unwrap()
                    .unwrap()
                    .direction
            });
        assert!(full_rank(rebuilt));
        assert_eq!(
            solve_test_geometry(receiver, positions),
            Err(VelocityError::SingularGeometry)
        );
    }

    #[test]
    fn estvel_rejects_coplanar_offsets_in_a_rotated_plane() {
        let receiver = [6_378_137.0, 0.1, 0.1];
        // All positions, including the receiver, satisfy z = x + y - 6378137.
        let positions = [
            [26_378_137.0, 12e6, 32e6],
            [22_378_137.0, -14e6, 2e6],
            [19_378_137.0, 16e6, 29e6],
            [25_378_137.0, -8e6, 11e6],
        ];
        let lines_of_sight = positions.map(|sat| rtklib_range_and_los(receiver, sat).1);
        assert!(full_rank(lines_of_sight.into_iter()));
        // Binary64 subtraction can also make these offsets span three dimensions.
        assert!(spans_three_dimensions(positions.into_iter().map(|sat| {
            std::array::from_fn(|i| exact_integer(sat[i] - receiver[i]))
        })));
        assert_eq!(
            solve_test_geometry(receiver, positions),
            Err(VelocityError::SingularGeometry)
        );
    }

    fn value(field: &Value) -> f64 {
        f64::from_bits(u64::from_str_radix(field.as_str().unwrap(), 16).unwrap())
    }

    fn vector<const N: usize>(field: &Value) -> [f64; N] {
        std::array::from_fn(|i| value(&field[i]))
    }
    #[test]
    fn estvel_matches_rtklib_pntpos_with_the_final_rescode_angles() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../fixtures-generators/rtklib_spp_oracle/estvel.json"
        ))
        .unwrap();
        let epochs = fixture["epochs"].as_array().unwrap();
        assert_eq!(epochs.len(), 120);
        for (epoch, case) in epochs.iter().enumerate() {
            let expected = &case["pntpos"];
            let receiver = vector(&expected["position_m"]);
            let geo = rtklib_ecef2pos(receiver);
            let rotation = ecef_to_enu_rotation(geo.lat_rad, geo.lon_rad);
            let mut rows = Vec::new();
            for (id, sat) in case["satellites"].as_object().unwrap() {
                if sat["used"] != true {
                    continue;
                }
                let observation = VelocityObservation {
                    satellite_id: id.parse().unwrap(),
                    value: value(&sat["doppler_hz"]),
                    carrier_hz: F_L1_HZ,
                    sat_clock_drift_s_s: value(&sat["drift_s_s"]),
                };
                let [x, y, z, vx, vy, vz] = vector(&sat["state"]);
                let row = DopplerRow::new(
                    &observation,
                    [x, y, z],
                    [vx, vy, vz],
                    vector(&sat["azel"]),
                    &rotation,
                )
                .unwrap();
                rows.extend(row);
            }
            let solution = estvel(receiver, &rows, DopplerEarthRotation::RtklibResdop).unwrap();
            assert_eq!(
                solution.velocity_m_s.map(f64::to_bits),
                vector::<3>(&expected["velocity_m_s"]).map(f64::to_bits),
                "epoch {epoch}"
            );
            assert_eq!(
                solution.clock_drift_s_s.to_bits(),
                value(&expected["drift_s_s"]).to_bits(),
                "epoch {epoch}"
            );
        }
    }
}

#[cfg(test)]
mod earth_rotation_tests {
    use super::*;
    use crate::constants::F_L1_HZ;

    /// Simulated receiver at 30 deg N, 130 deg E, 0 m height moving at ENU
    /// [-100, 200, 0] m/s with clock drift 1.5e-8 s/s observing six GPS
    /// satellites whose L1 Dopplers come from the exact Sagnac range
    /// derivative computed at 50 decimal digits in mpmath.
    #[test]
    fn range_derivative_option_recovers_moving_receiver_velocity_and_matches_mpmath() {
        let receiver = [
            -3_553_494.870_904_783,
            4_234_890.278_665_873,
            3_170_373.735_383_637_7,
        ];
        let v_true = [
            140.883_205_280_551_75,
            -12.325_683_343_243_87,
            173.205_080_756_887_72,
        ];
        let drift_true = 1.5e-8_f64;

        struct SimSat {
            id: &'static str,
            pos: [f64; 3],
            vel: [f64; 3],
            sclk: f64,
            dop_hz: f64,
        }

        let sats = [
            SimSat {
                id: "G01",
                pos: [
                    -8_179_274.986_509_371,
                    -1_462_029.298_932_750_7,
                    25_226_881.119_633_563,
                ],
                vel: [
                    2_743.810_894_629_162,
                    -1_908.710_359_032_000_7,
                    779.002_099_263_724_7,
                ],
                sclk: 0.0,
                dop_hz: -2_764.668_212_890_625,
            },
            SimSat {
                id: "G02",
                pos: [
                    -22_061_004.097_709_715,
                    7_545_757.934_171_025,
                    12_720_347.298_707_3,
                ],
                vel: [
                    2_700.924_846_526_91,
                    3_504.860_770_227_393,
                    2_605.139_809_751_554,
                ],
                sclk: 1.0e-11,
                dop_hz: 3_093.868_896_484_375,
            },
            SimSat {
                id: "G03",
                pos: [
                    -23_758_079.185_550_05,
                    10_708_092.923_280_697,
                    -5_130_693.847_767_5,
                ],
                vel: [
                    2_500.538_561_363_746,
                    4_637.346_272_374_03,
                    -1_900.495_066_497_420_8,
                ],
                sclk: -2.0e-11,
                dop_hz: 60.187_309_265_136_72,
            },
            SimSat {
                id: "G04",
                pos: [
                    -12_510_640.922_678_178,
                    23_016_021.536_090_683,
                    4_379_522.388_802_222,
                ],
                vel: [
                    -743.151_691_308_024_5,
                    153.005_032_966_342_2,
                    -2_927.002_069_379_8,
                ],
                sclk: 5.0e-12,
                dop_hz: -1_857.817_626_953_125,
            },
            SimSat {
                id: "G05",
                pos: [
                    8_788_460.664_715_026,
                    23_306_880.311_864_525,
                    9_218_779.163_922_878,
                ],
                vel: [
                    -768.166_584_269_331_1,
                    -887.496_720_226_628_8,
                    2_976.075_373_696_129,
                ],
                sclk: -1.0e-11,
                dop_hz: 2_425.852_539_062_5,
            },
            SimSat {
                id: "G06",
                pos: [
                    -2_933_604.809_297_801_5,
                    14_680_616.620_331_239,
                    21_938_711.413_155_492,
                ],
                vel: [
                    4_854.741_145_315_646_5,
                    -145.955_973_168_552_7,
                    746.835_825_895_580_2,
                ],
                sclk: 0.0,
                dop_hz: -3_029.775_146_484_375,
            },
        ];

        let observations: Vec<VelocityObservation> = sats
            .iter()
            .map(|sat| VelocityObservation {
                satellite_id: sat.id.parse().expect("sat id"),
                value: sat.dop_hz,
                carrier_hz: F_L1_HZ,
                sat_clock_drift_s_s: sat.sclk,
            })
            .collect();
        let lookup = |sat: GnssSatelliteId| {
            sats.iter()
                .find(|entry| entry.id.parse::<GnssSatelliteId>().ok() == Some(sat))
                .map(|entry| (entry.pos, entry.vel))
        };

        let corrected = solve_placed_with_earth_rotation(
            &observations,
            receiver,
            DopplerEarthRotation::RangeDerivative,
            lookup,
        )
        .expect("corrected solve");
        let rtklib = solve_placed_with_earth_rotation(
            &observations,
            receiver,
            DopplerEarthRotation::RtklibResdop,
            lookup,
        )
        .expect("rtklib solve");

        // 50-digit mpmath reference for the three-step fixed-point solution of the
        // exact same f64 geometry and f32-quantized Doppler observations.
        let mp_corrected_v = [
            140.883_198_708_216_86,
            -12.325_671_863_461_965,
            173.205_093_764_752_7,
        ];
        let mp_corrected_drift = 1.500_001_242_532_232_5e-8;
        let mp_rtklib_v = [
            140.892_027_211_132_64,
            -12.321_622_868_190_11,
            173.203_543_066_615_4,
        ];
        let mp_rtklib_drift = 1.500_976_725_792_312e-8;

        // Derived bound against 50-digit mpmath: rebuilding each unit direction
        // through satazel + sin/cos + E^T perturbs e by at most ~10*eps_f64
        // (~2.2e-15), amplified by max ||v_s|| (~5000 m/s) and ||K||_2 (~2.5)
        // gives <= 3e-11 m/s; use 1e-10 m/s (and 1e-10 / c for clock drift).
        let v_mp_bound = 1.0e-10;
        let drift_mp_bound = v_mp_bound / C_M_S;
        for i in 0..3 {
            assert!(
                (corrected.velocity_m_s[i] - mp_corrected_v[i]).abs() <= v_mp_bound,
                "corrected v[{i}]: got {}, mp {}",
                corrected.velocity_m_s[i],
                mp_corrected_v[i]
            );
            assert!(
                (rtklib.velocity_m_s[i] - mp_rtklib_v[i]).abs() <= v_mp_bound,
                "rtklib v[{i}]: got {}, mp {}",
                rtklib.velocity_m_s[i],
                mp_rtklib_v[i]
            );
        }
        assert!(
            (corrected.clock_drift_s_s - mp_corrected_drift).abs() <= drift_mp_bound,
            "corrected drift diff {}",
            (corrected.clock_drift_s_s - mp_corrected_drift).abs()
        );
        assert!(
            (rtklib.clock_drift_s_s - mp_rtklib_drift).abs() <= drift_mp_bound,
            "rtklib drift diff {}",
            (rtklib.clock_drift_s_s - mp_rtklib_drift).abs()
        );

        // Against the true simulated velocity, RangeDerivative error is bounded by
        // f32 Doppler quantization (< 2e-5 m/s), whereas RTKLIB's opposite sign
        // introduces a 9.83 mm/s velocity error (~530x larger).
        let err_norm = |v: [f64; 3]| {
            let dx = v[0] - v_true[0];
            let dy = v[1] - v_true[1];
            let dz = v[2] - v_true[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
        let corrected_err = err_norm(corrected.velocity_m_s);
        let rtklib_err = err_norm(rtklib.velocity_m_s);
        assert!(
            corrected_err < 5.0e-5,
            "corrected velocity error {corrected_err} m/s"
        );
        assert!(
            (rtklib_err - 9.832_518e-3).abs() < 1.0e-5,
            "expected ~9.83 mm/s RTKLIB error, got {rtklib_err} m/s"
        );
        assert!((corrected.clock_drift_s_s - drift_true).abs() < 5.0e-14);
        assert!((rtklib.clock_drift_s_s - drift_true).abs() > 9.0e-12);

        // Covariance under RangeDerivative matches the 50-digit mpmath Jacobian
        // product J J^T (with opposite Earth-rotation feedback sign from RTKLIB).
        let mp_cov_c_diag = [
            1.496_085_011_759_195,
            2.518_571_093_068_455_4,
            1.898_956_410_441_973_7,
            2.012_675_655_372_754_4,
        ];
        let mp_cov_r_diag = [
            1.496_115_279_871_171_7,
            2.518_541_656_687_675_6,
            1.898_956_995_712_685_7,
            2.012_675_538_132_472,
        ];
        let mp_cov_c_01 = -1.321_906_943_791_903_3;
        let mp_cov_r_01 = -1.321_918_803_217_208;
        let scale = [1.0, 1.0, 1.0, C_M_S];
        for i in 0..4 {
            let got_c = corrected.state_covariance[i][i] * scale[i] * scale[i];
            let got_r = rtklib.state_covariance[i][i] * scale[i] * scale[i];
            assert!(
                (got_c - mp_cov_c_diag[i]).abs() < 1.0e-11,
                "cov_c[{i},{i}] got {got_c}, mp {}",
                mp_cov_c_diag[i]
            );
            assert!(
                (got_r - mp_cov_r_diag[i]).abs() < 1.0e-11,
                "cov_r[{i},{i}] got {got_r}, mp {}",
                mp_cov_r_diag[i]
            );
        }
        assert!(
            (corrected.state_covariance[0][1] - mp_cov_c_01).abs() < 1.0e-11,
            "cov_c[0,1] got {}",
            corrected.state_covariance[0][1]
        );
        assert!(
            (rtklib.state_covariance[0][1] - mp_cov_r_01).abs() < 1.0e-11,
            "cov_r[0,1] got {}",
            rtklib.state_covariance[0][1]
        );
    }
}
