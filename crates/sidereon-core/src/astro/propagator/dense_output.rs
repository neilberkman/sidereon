use crate::astro::integrators::recover_step_component;
use crate::astro::math::wide::{Real, Wide};
use crate::astro::state::CartesianState;
use crate::astro::state::StateDerivative;
use nalgebra::Vector3;

/// Error returned when dense propagation output cannot be evaluated.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DenseOutputError {
    /// A segment query lies outside the segment's allowed time interval.
    #[error("Time {t} out of range [{t_start}, {t_end}] (theta={theta})")]
    SegmentOutOfRange {
        /// Epoch supplied to [`DenseSegment::eval`] for the failed segment query.
        /// This is the query value retained for the range-error message.
        t: f64,
        /// Start epoch copied from the segment for the failed range query.
        t_start: f64,
        /// Endpoint epoch computed as `t_start + h` for the failed range query.
        t_end: f64,
        /// Normalized query coordinate computed by [`DenseSegment::eval`] as `(t - t_start) / h`.
        /// For `|h| < 1e-18`, the diagnostic reports `0.0`.
        theta: f64,
    },
    /// No dense segments are available for evaluation.
    #[error("Dense output is empty")]
    Empty,
    /// A collection query lies outside the covered time interval.
    #[error("Time {t} out of range [{t_min}, {t_max}]")]
    OutputOutOfRange {
        /// Epoch supplied to [`DenseOutput::eval`] for the failed collection query.
        t: f64,
        /// Lower covered epoch, computed from the first segment start and last segment endpoint.
        /// The evaluator reports this error only when the query is less than `t_min - 1e-7`.
        t_min: f64,
        /// Upper covered epoch, computed from the first segment start and last segment endpoint.
        /// The evaluator reports this error only when the query is greater than `t_max + 1e-7`.
        t_max: f64,
    },
    /// A dense query requires a finite epoch.
    #[error("Dense output epoch {t} is not finite")]
    NonFiniteEpoch {
        /// The requested epoch.
        t: f64,
    },
    /// The selected state contains a non-finite epoch or Cartesian component.
    #[error("Dense output state at {t} is not finite")]
    NonFiniteState {
        /// The requested epoch.
        t: f64,
    },
}

#[cfg(test)]
mod error_display_tests {
    use super::DenseOutputError;

    #[test]
    fn dense_output_error_display_preserves_evaluation_messages() {
        let cases = [
            (
                DenseOutputError::SegmentOutOfRange {
                    t: 3.0,
                    t_start: 0.0,
                    t_end: 1.0,
                    theta: 3.0,
                },
                "Time 3 out of range [0, 1] (theta=3)",
            ),
            (DenseOutputError::Empty, "Dense output is empty"),
            (
                DenseOutputError::OutputOutOfRange {
                    t: 3.0,
                    t_min: 0.0,
                    t_max: 1.0,
                },
                "Time 3 out of range [0, 1]",
            ),
        ];

        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn zero_length_dense_segment_returns_post_step_state_and_rejects_other_epochs() {
        use super::{DenseOutput, DenseSegment};
        use crate::astro::state::{CartesianState, StateDerivative};
        use nalgebra::Vector3;

        let t = 831_902_460.0;
        let y_start = CartesianState::new(t, [7000.0, 0.0, 0.0], [0.0, 7.546, 0.0]);
        let y_end = CartesianState::new(t, [7000.0, 0.00022638, 0.0], [-0.00000024, 7.546, 0.0]);
        let zero_ks = [StateDerivative {
            dpos_km_s: Vector3::zeros(),
            dvel_km_s2: Vector3::zeros(),
        }; 7];
        let seg = DenseSegment::from_dp54_stages(t, 0.0, y_start, y_end, &zero_ks);

        assert_eq!(seg.eval(t).expect("eval at endpoint"), y_end);
        assert!(matches!(
            seg.eval(t + 1.0e-6),
            Err(DenseOutputError::SegmentOutOfRange { .. })
        ));
        let dense = DenseOutput {
            segments: vec![seg],
        };
        assert_eq!(dense.eval(t).expect("dense eval at endpoint"), y_end);
    }
}

/// Dense output segment for continuous interpolation.
/// Currently implements Shampine's 4th-order continuous extension for DP5(4).
#[derive(Debug, Clone)]
pub struct DenseSegment {
    /// Absolute TDB epoch in seconds at the beginning of the accepted DP54 step.
    pub t_start: f64,
    /// Signed duration in seconds of the accepted step, following the requested propagation direction.
    pub h: f64,
    /// [`CartesianState`] at the beginning of the accepted step, used as the interpolation base.
    pub y_start: CartesianState,
    /// [`CartesianState`] produced at the accepted step endpoint and returned for exact endpoint evaluation.
    pub y_end: CartesianState,
    /// Seven Dormand-Prince derivative stages captured for the accepted step; position derivatives are in kilometers per second and velocity derivatives in kilometers per second squared.
    pub ks: [StateDerivative; 7],
}

// P[i, j] coefficients for theta^1, theta^2, theta^3, theta^4
const P_COL1: [f64; 7] = [
    -8048581381.0 / 2820520608.0,
    0.0,
    131558114200.0 / 32700410799.0,
    -1754552775.0 / 470086768.0,
    127303824393.0 / 49829197408.0,
    -282668133.0 / 205662961.0,
    40617522.0 / 29380423.0,
];

const P_COL2: [f64; 7] = [
    8663915743.0 / 2820520608.0,
    0.0,
    -68118460800.0 / 10900136933.0,
    14199869525.0 / 1410260304.0,
    -318862633887.0 / 49829197408.0,
    2019193451.0 / 616988883.0,
    -110615467.0 / 29380423.0,
];

const P_COL3: [f64; 7] = [
    -12715105075.0 / 11282082432.0,
    0.0,
    87487479700.0 / 32700410799.0,
    -10690763975.0 / 1880347072.0,
    701980252875.0 / 199316789632.0,
    -1453857185.0 / 822651844.0,
    69997945.0 / 29380423.0,
];

enum SegmentLocation {
    Start,
    End,
    Interior(f64),
}

impl DenseSegment {
    /// Evaluate the interpolant at time t.
    /// Returns Err if t is out of range [t_start, t_start + h] (with a small epsilon).
    pub fn eval(&self, t: f64) -> Result<CartesianState, DenseOutputError> {
        let theta = match self.location(t)? {
            SegmentLocation::Start => return finite_state(self.y_start, t),
            SegmentLocation::End => return finite_state(self.y_end, t),
            SegmentLocation::Interior(theta) => theta,
        };
        let theta2 = theta * theta;
        let theta3 = theta2 * theta;
        let theta4 = theta3 * theta;

        // Even a vanishing fourth power can contribute after multiplication
        // by a large rate and step. Recompute the fraction as well, since
        // the division itself can underflow.
        let small_fraction = (!theta4.is_normal() && self.h.is_finite()).then(|| {
            let offset = t - self.t_start;
            let h = Wide::from(self.h);
            let theta = if offset.is_sign_negative() == self.h.is_sign_negative() {
                Wide::from(offset) / h
            } else {
                Wide::from(0.0)
            };
            std::array::from_fn::<_, 7, _>(|i| {
                let cubic = Wide::from(P_COL2[i]) + theta * Wide::from(P_COL3[i]);
                let quadratic = Wide::from(P_COL1[i]) + theta * cubic;
                let linear = Wide::from(if i == 0 { 1.0 } else { 0.0 });
                h * theta * (linear + theta * quadratic)
            })
        });

        let mut dpos = Vector3::zeros();
        let mut dvel = Vector3::zeros();

        let mut weights = [0.0; 7];
        weights[0] = theta + P_COL1[0] * theta2 + P_COL2[0] * theta3 + P_COL3[0] * theta4;
        for (i, weight) in weights.iter_mut().enumerate().skip(1) {
            *weight = P_COL1[i] * theta2 + P_COL2[i] * theta3 + P_COL3[i] * theta4;
        }
        for (rate, weight) in self.ks.iter().zip(weights) {
            dpos += rate.dpos_km_s * weight;
            dvel += rate.dvel_km_s2 * weight;
        }

        let advance = |base: Vector3<f64>,
                       sum: Vector3<f64>,
                       rate: fn(&StateDerivative, usize) -> f64| {
            let native = base + sum * self.h;
            Vector3::from(std::array::from_fn(|axis| {
                if let Some(w) = small_fraction {
                    if !base[axis].is_finite() || self.ks.iter().any(|k| !rate(k, axis).is_finite())
                    {
                        return f64::NAN;
                    }
                    return self
                        .ks
                        .iter()
                        .zip(w)
                        .fold(Wide::from(base[axis]), |sum, (k, w)| {
                            sum + w * Wide::from(rate(k, axis))
                        })
                        .to_f64();
                }
                let terms = self.ks.iter().zip(weights).map(|(k, w)| (w, rate(k, axis)));
                recover_step_component(native[axis], base[axis], self.h, terms)
            }))
        };
        finite_state(
            CartesianState {
                epoch_tdb_seconds: t,
                position_km: advance(self.y_start.position_km, dpos, |k, axis| k.dpos_km_s[axis]),
                velocity_km_s: advance(self.y_start.velocity_km_s, dvel, |k, axis| {
                    k.dvel_km_s2[axis]
                }),
            },
            t,
        )
    }

    fn location(&self, t: f64) -> Result<SegmentLocation, DenseOutputError> {
        if !t.is_finite() {
            return Err(DenseOutputError::NonFiniteEpoch { t });
        }
        // The end of a zero-length segment is its post-step state.
        let t_end = self.t_end();
        if t == t_end {
            return Ok(SegmentLocation::End);
        }
        if t == self.t_start {
            return Ok(SegmentLocation::Start);
        }
        if self.h == 0.0 {
            return Err(DenseOutputError::SegmentOutOfRange {
                t,
                t_start: self.t_start,
                t_end,
                theta: 0.0,
            });
        }
        // The recorded epoch can differ by one ULP across a binade boundary.
        if t == self.y_end.epoch_tdb_seconds
            && (t - t_end).abs() <= 2.0 * f64::EPSILON * t.abs().max(self.t_start.abs())
        {
            return Ok(SegmentLocation::End);
        }

        let theta = (t - self.t_start) / self.h;
        if !(-1e-12..=1.0 + 1e-12).contains(&theta) {
            return Err(DenseOutputError::SegmentOutOfRange {
                t,
                t_start: self.t_start,
                t_end,
                theta: if self.h.abs() < 1e-18 { 0.0 } else { theta },
            });
        }
        Ok(SegmentLocation::Interior(theta.clamp(0.0, 1.0)))
    }

    fn acceleration_km_s2(&self, t: f64) -> Result<Vector3<f64>, DenseOutputError> {
        let theta = match self.location(t)? {
            SegmentLocation::Start => return Ok(self.ks[0].dvel_km_s2),
            SegmentLocation::End => return Ok(self.ks[6].dvel_km_s2),
            SegmentLocation::Interior(theta) => theta,
        };
        let theta2 = theta * theta;
        let theta3 = theta2 * theta;
        let mut acceleration = Vector3::zeros();
        for (i, stage) in self.ks.iter().enumerate() {
            let constant = f64::from(i == 0);
            let weight = constant
                + 2.0 * P_COL1[i] * theta
                + 3.0 * P_COL2[i] * theta2
                + 4.0 * P_COL3[i] * theta3;
            acceleration += stage.dvel_km_s2 * weight;
        }
        Ok(acceleration)
    }

    /// Builds a segment from the seven stages captured for one accepted DP54 step.
    /// The stage array and the supplied start/end states are copied into the segment for interpolation and endpoint evaluation.
    pub fn from_dp54_stages(
        t_start: f64,
        h: f64,
        y_start: CartesianState,
        y_end: CartesianState,
        ks: &[StateDerivative; 7],
    ) -> Self {
        Self {
            t_start,
            h,
            y_start,
            y_end,
            ks: *ks,
        }
    }

    /// Returns the segment endpoint epoch as `t_start + h`.
    /// For reverse-time propagation, this endpoint is earlier than `t_start`.
    pub fn t_end(&self) -> f64 {
        self.t_start + self.h
    }
}

fn finite_state(state: CartesianState, t: f64) -> Result<CartesianState, DenseOutputError> {
    if state.epoch_tdb_seconds.is_finite()
        && state
            .position_km
            .iter()
            .chain(state.velocity_km_s.iter())
            .all(|x| x.is_finite())
    {
        Ok(state)
    } else {
        Err(DenseOutputError::NonFiniteState { t })
    }
}

/// Collection of dense segments covering a full propagation range.
#[derive(Debug, Clone, Default)]
pub struct DenseOutput {
    /// Accepted-step interpolants in propagation order.
    /// DP54 appends one [`DenseSegment`] for each accepted step when dense output is enabled; a zero-duration request leaves this vector empty, and [`DenseOutput::eval`] relies on the ordering when locating a segment.
    pub segments: Vec<DenseSegment>,
}

impl DenseOutput {
    /// Returns the ordered bounds `(t_min, t_max)` in TDB seconds past J2000,
    /// or `None` if there are no segments.
    ///
    /// The bounds are the first segment's start and the last segment's
    /// computed endpoint, in chronological order for either propagation direction.
    /// These are the bounds reported by [`DenseOutputError::OutputOutOfRange`].
    /// [`Self::eval`] applies a collection-level tolerance of `1e-7` seconds
    /// and checks the selected segment's interpolation range separately.
    #[must_use]
    pub fn coverage_tdb_seconds(&self) -> Option<(f64, f64)> {
        let t_start = self.segments.first()?.t_start;
        let t_end = self.segments.last()?.t_end();
        Some(if t_start <= t_end {
            (t_start, t_end)
        } else {
            (t_end, t_start)
        })
    }

    /// Returns the ordered bounds using the recorded final state's epoch,
    /// which may differ from the computed endpoint due to rounding.
    pub(crate) fn state_coverage_tdb_seconds(&self) -> Option<(f64, f64)> {
        let (t_min, t_max) = self.coverage_tdb_seconds()?;
        let last = self.segments.last()?;
        let end = last.y_end.epoch_tdb_seconds;
        if end == last.t_end() && !t_min.is_nan() && !t_max.is_nan() {
            Some((t_min, t_max))
        } else {
            let start = self.segments.first()?.t_start;
            Some((start.min(end), start.max(end)))
        }
    }

    /// Evaluate the interpolated state at any time t within the covered range.
    pub fn eval(&self, t: f64) -> Result<CartesianState, DenseOutputError> {
        self.segment_at(t)?.eval(t)
    }

    pub(crate) fn acceleration_km_s2(&self, t: f64) -> Option<Vector3<f64>> {
        let (t_min, t_max) = self.state_coverage_tdb_seconds()?;
        if !(t_min..=t_max).contains(&t) {
            return None;
        }
        self.segment_at(t).ok()?.acceleration_km_s2(t).ok()
    }

    fn segment_at(&self, t: f64) -> Result<&DenseSegment, DenseOutputError> {
        if !t.is_finite() {
            return Err(DenseOutputError::NonFiniteEpoch { t });
        }
        let (t_min, t_max) = self.coverage_tdb_seconds().ok_or(DenseOutputError::Empty)?;

        if t < t_min - 1e-7 || t > t_max + 1e-7 {
            return Err(DenseOutputError::OutputOutOfRange { t, t_min, t_max });
        }

        // Binary search for the correct segment
        let forward = self.segments[0].t_start == t_min;
        let idx = if forward {
            self.segments
                .partition_point(|s| s.t_start <= t)
                .saturating_sub(1)
        } else {
            self.segments
                .partition_point(|s| s.t_start >= t)
                .saturating_sub(1)
        };

        Ok(&self.segments[idx])
    }
}
