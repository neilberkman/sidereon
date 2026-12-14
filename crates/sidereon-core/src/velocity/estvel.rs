//! RTKLIB demo5 Doppler residuals and receiver velocity iteration.

use super::{
    assemble_solution, ensure_no_duplicates, validate_observations, velocity_state_covariance,
    VelocityError, VelocityObservation, VelocitySolution,
};
use crate::astro::math::dyadic::scale_exact;
use crate::astro::math::linear::{mat4_vec4, rtklib_lsq_with_inverse};
use crate::astro::math::vec3;
use crate::constants::{C_M_S, OMEGA_E_DOT_RAD_S};
use crate::dop::ecef_to_enu_rotation;
use crate::estimation::substrate::frames::{rtklib_ecef2pos, rtklib_range_and_los, rtklib_satazel};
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

    fn residual(&self, receiver: [f64; 3], x: [f64; 4]) -> f64 {
        let relative = std::array::from_fn(|i| self.velocity[i] - x[i]);
        let rotation = OMEGA_E_DOT_RAD_S / C_M_S
            * (self.velocity[1] * receiver[0] + self.position[1] * x[0]
                - self.velocity[0] * receiver[1]
                - self.position[0] * x[1]);
        let rate = vec3::dot3(relative, self.direction) + rotation;
        self.measured - (rate + x[3] - self.clock_rate)
    }

    fn design(&self) -> [f64; 4] {
        let [x, y, z] = self.direction;
        [-x, -y, -z, 1.0].map(|value| value / self.sigma)
    }
}

pub(crate) fn solve_placed(
    observations: &[VelocityObservation],
    receiver: [f64; 3],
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
    estvel(receiver, &rows)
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
fn unit_covariance(rows: &[DopplerRow], gains: &[[f64; 4]], steps: usize) -> [[f64; 4]; 4] {
    let mut feedback = [[0.0; 2]; 4];
    for (row, &gain) in rows.iter().zip(gains) {
        let rate = OMEGA_E_DOT_RAD_S / C_M_S;
        for (f, k) in feedback.iter_mut().zip(gain) {
            f[0] -= k * (rate * row.position[1]);
            f[1] += k * (rate * row.position[0]);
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

fn estvel(receiver: [f64; 3], rows: &[DopplerRow]) -> Result<VelocitySolution, VelocityError> {
    let mut x = [0.0; 4];
    let mut equations = Vec::with_capacity(rows.len());
    for steps in 1..=10 {
        equations.clear();
        equations.extend(
            rows.iter()
                .map(|row| (row.design(), row.residual(receiver, x) / row.sigma)),
        );
        let (dx, inverse) = rtklib_lsq_with_inverse(&equations, 4).map_err(|_| OUT_OF_RANGE)?;
        for i in 0..4 {
            x[i] += dx[i];
        }
        // RTKLIB norm sums from the last component and keeps the stopping step.
        if dx.iter().rev().fold(0.0, |sum, d| sum + d * d).sqrt() < STEP_TOLERANCE_M_S {
            let residuals = rows
                .iter()
                .map(|row| (row.sat, row.residual(receiver, x)))
                .collect();
            let gains: Vec<_> = rows
                .iter()
                .map(|row| range_rate_gain(row, &inverse))
                .collect();
            let covariance = velocity_state_covariance(unit_covariance(rows, &gains, steps));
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
        solve_placed(&observations, receiver, |sat| {
            Some((positions[usize::from(sat.prn) - 1], [1e-8, 0.0, 0.0]))
        })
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
            let solution = estvel(receiver, &rows).unwrap();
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
