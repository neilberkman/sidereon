//! Scenario-driven synthetic GNSS observable generation.
//!
//! The module is sans I/O: callers pass a typed scenario and, when needed, an
//! already loaded ephemeris source. The output is a set of contiguous arrays
//! plus a ground-truth term ledger. RINEX OBS text is an explicit serialization
//! step through the existing in-core RINEX observation writer.

use std::cell::Cell;
use std::collections::BTreeMap;

use crate::astro::constants::earth::GM_EARTH_M3_S2;
use crate::astro::math::vec3::{dot3, norm3, sub3};
use crate::astro::time::civil::{civil_from_j2000_seconds, day_of_year, second_of_day};
use crate::astro::time::model::TimeScale;
use crate::atmosphere::{ionex_slant_delay, Ionex};
use crate::clock_stability::PowerLawNoiseType;
use crate::constants::{C_M_S, F_L1_HZ, OMEGA_E_DOT_RAD_S};
use crate::frame::{geodetic_to_itrf, itrf_to_geodetic, ItrfPositionM, Wgs84Geodetic};
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::observables::{predict, ObservableEphemerisSource, ObservableState, ObservablesError};
use crate::rinex_obs::{ObsEpoch, ObsEpochTime, ObsHeader, ObsValue, PgmRunByDate, RinexObs};
use crate::sample_grid::{reserve_one, reserved, GridError, DEFAULT_LIST_BYTES};
use crate::spp::{
    sat_model_checked, Corrections, EphemerisSource, KlobucharCoeffs, SatModelEnv, SatModelGap,
    SppIonosphere, SppModelRecipe, SurfaceMet,
};
use crate::validate;

/// Version of the serialized scenario schema accepted by this module.
pub const SCENARIO_SCHEMA_VERSION: u32 = 1;

/// Engine version string that participates in the determinism contract.
pub const SCENARIO_ENGINE_VERSION: &str =
    concat!(env!("CARGO_PKG_VERSION"), ":scenario-observables-v1");

/// Default deterministic seed for examples and tests.
pub const DEFAULT_SCENARIO_SEED: u64 = 0x515c_1e7e_0b5e_a11d;

const RINEX_QUANTIZATION: f64 = 1000.0;
/// Steps per metre of the `APPROX POSITION XYZ` record.
const RINEX_POSITION_QUANTIZATION: f64 = 10_000.0;
/// Steps per second of the seconds of an epoch record.
const RINEX_EPOCH_TICKS_PER_S: i64 = 10_000_000;
const FIXED_POINT_ITERS: usize = 8;
const NOISE_STREAM_OBSERVABLE: u64 = 0x0b5e_a11d_f00d_0001;
const NOISE_STREAM_RECEIVER_CLOCK: u64 = 0x0b5e_a11d_f00d_0002;
const NOISE_STREAM_SAT_CLOCK: u64 = 0x0b5e_a11d_f00d_0003;

/// Error returned by scenario validation or generation.
#[derive(Debug, thiserror::Error)]
pub enum ScenarioError {
    /// A scenario field was malformed, non-finite, or outside its domain.
    #[error("invalid scenario {field}: {reason}")]
    InvalidInput {
        /// The invalid field name.
        field: &'static str,
        /// The validation failure reason.
        reason: &'static str,
    },
    /// The scenario names external products but no source was supplied.
    #[error("scenario requires an external ephemeris source")]
    ExternalSourceRequired,
    /// The supplied external source identity does not match the scenario.
    #[error("external source identity mismatch for {field}: expected {expected}, got {actual}")]
    ExternalSourceMismatch {
        /// Field carrying the mismatched source identity.
        field: &'static str,
        /// Identity declared by the scenario.
        expected: String,
        /// Identity supplied with the loaded source.
        actual: String,
    },
    /// The scenario names an external ionosphere product but none was supplied.
    #[error("scenario requires a declared IONEX source")]
    ExternalIonosphereRequired,
    /// Supplied ionosphere product evaluation failed.
    #[error("ionosphere evaluation failed: {0}")]
    Ionosphere(String),
    /// The ephemeris source had no usable state for the satellite.
    #[error("no ephemeris state for {satellite}")]
    NoEphemeris {
        /// Satellite whose state was unavailable.
        satellite: GnssSatelliteId,
    },
    /// The ephemeris source refused the satellite's state because producing
    /// it reads UT1 outside the UT1 table under a strict UT1 policy.
    #[error("ephemeris state for {satellite} refused: {reason}")]
    Ut1OutsideCoverage {
        /// Satellite whose state was refused.
        satellite: GnssSatelliteId,
        /// Which side of the UT1 table the refused instant falls on.
        reason: crate::astro::time::DegradeReason,
    },
    /// Observable prediction failed while forming Doppler or geometry metadata.
    #[error("observable prediction failed: {0}")]
    Observable(ObservablesError),
    /// Receiver frame conversion failed.
    #[error("frame conversion failed: {0}")]
    Frame(String),
}

/// Versioned synthetic-observable scenario.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Scenario {
    /// Schema version. Must equal [`SCENARIO_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Seed for every deterministic random stream.
    pub seed: u64,
    /// Epoch grid to simulate.
    pub epochs: ScenarioEpochRange,
    /// Receiver truth model.
    pub receiver: ScenarioReceiver,
    /// Satellite source selection.
    pub constellation: ScenarioConstellation,
    /// Per-constellation observable and carrier selection.
    pub signals: Vec<ScenarioSignal>,
    /// Independent error-budget switches and parameters.
    pub error_budget: ScenarioErrorBudget,
}

impl Scenario {
    /// Validate the schema and numeric domains.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        if self.schema_version != SCENARIO_SCHEMA_VERSION {
            return Err(invalid("schema_version", "unsupported schema version"));
        }
        self.epochs.validate()?;
        self.receiver.validate()?;
        self.constellation.validate()?;
        if self.signals.is_empty() {
            return Err(invalid("signals", "must not be empty"));
        }
        for signal in &self.signals {
            signal.validate()?;
        }
        self.error_budget.validate()?;
        Ok(())
    }

    /// Satellites named by the scenario, in scenario order.
    pub fn satellites(&self) -> Vec<GnssSatelliteId> {
        match &self.constellation {
            ScenarioConstellation::ExternalProducts { satellites, .. } => satellites.clone(),
            ScenarioConstellation::SyntheticKeplerian { satellites } => {
                satellites.iter().map(|sat| sat.satellite_id).collect()
            }
        }
    }
}

/// Most epochs a scenario is simulated at by default, 780,903,144: 24 years at
/// one epoch per second.
///
/// The epoch list, the receiver truth and the epoch offsets, which every epoch
/// adds to, take 64 GiB of memory at this length. On targets with 32-bit
/// addresses the number is 12,201,611, at 1 GiB. The `_and_limit` functions take
/// another number.
pub const DEFAULT_MAX_SCENARIO_EPOCHS: u64 = DEFAULT_LIST_BYTES
    / (core::mem::size_of::<f64>()
        + core::mem::size_of::<SyntheticReceiverTruth>()
        + core::mem::size_of::<u64>()) as u64;

/// Inclusive-start regular epoch grid.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScenarioEpochRange {
    /// First receive epoch, seconds since J2000 in the selected GNSS time scale.
    pub start_j2000_s: f64,
    /// Number of epochs to generate.
    pub count: usize,
    /// Spacing between epochs in seconds.
    pub cadence_s: f64,
}

impl ScenarioEpochRange {
    /// Validate finite positive cadence and non-empty count.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        validate::finite(self.start_j2000_s, "epochs.start_j2000_s").map_err(map_field)?;
        if self.count == 0 {
            return Err(invalid("epochs.count", "must be positive"));
        }
        validate::finite_positive(self.cadence_s, "epochs.cadence_s").map_err(map_field)?;
        Ok(())
    }

    /// Epoch seconds since J2000 in generation order, of at most `max_epochs`
    /// epochs.
    ///
    /// A larger [`count`](Self::count), or one the memory has no room for, is
    /// refused with [`ScenarioError::InvalidInput`] naming `epochs.count`. The
    /// other fields are not checked; [`Self::validate`] does that.
    pub fn try_epochs_j2000_s(&self, max_epochs: u64) -> Result<Vec<f64>, ScenarioError> {
        let refused = |error: GridError| invalid("epochs.count", error.reason());
        if self.count as u64 > max_epochs {
            return Err(refused(GridError::TooMany));
        }
        let mut epochs = reserved(self.count).map_err(refused)?;
        epochs.extend((0..self.count).map(|idx| self.start_j2000_s + self.cadence_s * idx as f64));
        Ok(epochs)
    }

    /// Epoch seconds since J2000 in generation order.
    ///
    /// The list has [`count`](Self::count) entries whatever that number is, and
    /// the function has no error to return: a count the memory has no room for
    /// panics or ends the process. [`Self::try_epochs_j2000_s`] refuses it.
    pub fn epochs_j2000_s(&self) -> Vec<f64> {
        (0..self.count)
            .map(|idx| self.start_j2000_s + self.cadence_s * idx as f64)
            .collect()
    }
}

/// Receiver truth model.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScenarioReceiver {
    /// Receiver fixed at one WGS84 geodetic position.
    StaticGeodetic {
        /// Fixed geodetic position.
        position: ScenarioGeodeticPosition,
    },
    /// Receiver position interpolated between geodetic waypoints.
    KinematicWaypoints {
        /// Waypoints keyed by offset from the first scenario epoch.
        waypoints: Vec<ScenarioReceiverWaypoint>,
    },
}

impl ScenarioReceiver {
    /// Validate receiver fields.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        match self {
            Self::StaticGeodetic { position } => position.validate(),
            Self::KinematicWaypoints { waypoints } => {
                if waypoints.len() < 2 {
                    return Err(invalid("receiver.waypoints", "must contain at least two"));
                }
                let mut previous = None;
                for waypoint in waypoints {
                    waypoint.validate()?;
                    if previous.is_some_and(|t| waypoint.offset_s <= t) {
                        return Err(invalid(
                            "receiver.waypoints.offset_s",
                            "must increase strictly",
                        ));
                    }
                    previous = Some(waypoint.offset_s);
                }
                Ok(())
            }
        }
    }
}

/// WGS84 geodetic position in radians and meters.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScenarioGeodeticPosition {
    /// Geodetic latitude in radians.
    pub lat_rad: f64,
    /// Geodetic longitude in radians, positive east.
    pub lon_rad: f64,
    /// Ellipsoidal height in meters.
    pub height_m: f64,
}

impl ScenarioGeodeticPosition {
    /// Convert to the frame-typed geodetic value.
    pub fn to_wgs84(self) -> Result<Wgs84Geodetic, ScenarioError> {
        Wgs84Geodetic::new(self.lat_rad, self.lon_rad, self.height_m)
            .map_err(|error| ScenarioError::Frame(error.to_string()))
    }

    /// Validate the geodetic value.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        self.to_wgs84().map(|_| ())
    }
}

/// Kinematic receiver waypoint.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScenarioReceiverWaypoint {
    /// Seconds after the scenario start epoch.
    pub offset_s: f64,
    /// Receiver position at this waypoint.
    pub position: ScenarioGeodeticPosition,
    /// Optional ECEF velocity to report at the waypoint.
    pub velocity_ecef_m_s: Option<[f64; 3]>,
}

impl ScenarioReceiverWaypoint {
    /// Validate finite time, position, and optional velocity.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        validate::finite(self.offset_s, "receiver.waypoint.offset_s").map_err(map_field)?;
        self.position.validate()?;
        if let Some(velocity) = self.velocity_ecef_m_s {
            validate::finite_vec3(velocity, "receiver.waypoint.velocity_ecef_m_s")
                .map_err(map_field)?;
        }
        Ok(())
    }
}

/// Product class for a declared external scenario input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioExternalProductKind {
    /// Precise SP3 orbit and clock product.
    Sp3,
    /// Broadcast navigation product.
    Broadcast,
    /// Two-line element product evaluated through the crate's TLE path.
    Tle,
    /// IONEX vertical-TEC grid product.
    Ionex,
}

/// Stable identity of an external product named by a scenario.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ScenarioExternalProduct {
    /// External product class.
    pub kind: ScenarioExternalProductKind,
    /// Caller-controlled stable product identifier, such as a catalog path or name.
    pub product_id: String,
    /// Core-verified content fingerprint string for the supplied product.
    pub content_digest: String,
}

impl ScenarioExternalProduct {
    /// Validate non-empty product identity fields.
    pub fn validate(&self, field: &'static str) -> Result<(), ScenarioError> {
        if self.product_id.is_empty() {
            return Err(invalid(field, "product_id must not be empty"));
        }
        if self.content_digest.is_empty() {
            return Err(invalid(field, "content_digest must not be empty"));
        }
        if !self.product_id.is_ascii() || !self.content_digest.is_ascii() {
            return Err(invalid(field, "identity fields must be ASCII"));
        }
        Ok(())
    }

    fn label(&self) -> String {
        format!(
            "{:?}:{}:{}",
            self.kind, self.product_id, self.content_digest
        )
    }
}

/// Satellite source selection for a scenario.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScenarioConstellation {
    /// Satellites are evaluated from an external loaded source.
    ExternalProducts {
        /// Declared external orbit or navigation product identity.
        source: ScenarioExternalProduct,
        /// Satellites to request from the external source.
        satellites: Vec<GnssSatelliteId>,
    },
    /// Satellites are evaluated from in-scenario Keplerian elements.
    SyntheticKeplerian {
        /// Synthetic Keplerian orbit records.
        satellites: Vec<SyntheticKeplerOrbit>,
    },
}

impl ScenarioConstellation {
    /// Validate that at least one satellite is present and all orbit records are valid.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        match self {
            Self::ExternalProducts { source, satellites } => {
                source.validate("constellation.source")?;
                if source.kind == ScenarioExternalProductKind::Ionex {
                    return Err(invalid(
                        "constellation.source.kind",
                        "must be sp3, broadcast, or tle",
                    ));
                }
                if satellites.is_empty() {
                    return Err(invalid("constellation.satellites", "must not be empty"));
                }
                Ok(())
            }
            Self::SyntheticKeplerian { satellites } => {
                if satellites.is_empty() {
                    return Err(invalid("constellation.satellites", "must not be empty"));
                }
                for satellite in satellites {
                    satellite.validate()?;
                }
                Ok(())
            }
        }
    }
}

/// One synthetic two-body Keplerian satellite.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SyntheticKeplerOrbit {
    /// Satellite identifier used in output arrays and RINEX.
    pub satellite_id: GnssSatelliteId,
    /// Semi-major axis in meters.
    pub semi_major_axis_m: f64,
    /// Eccentricity, in `[0, 1)`.
    pub eccentricity: f64,
    /// Inclination in radians.
    pub inclination_rad: f64,
    /// Right ascension of ascending node in radians.
    pub raan_rad: f64,
    /// Argument of perigee in radians.
    pub arg_perigee_rad: f64,
    /// Mean anomaly at `epoch_j2000_s`, radians.
    pub mean_anomaly_rad: f64,
    /// Element epoch, seconds since J2000.
    pub epoch_j2000_s: f64,
    /// Nominal satellite clock offset at the element epoch, seconds.
    pub clock_bias_s: f64,
    /// Nominal satellite clock drift, seconds per second.
    pub clock_drift_s_s: f64,
}

impl SyntheticKeplerOrbit {
    /// Validate orbit fields.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        validate::finite_positive(self.semi_major_axis_m, "orbit.semi_major_axis_m")
            .map_err(map_field)?;
        validate::finite(self.eccentricity, "orbit.eccentricity").map_err(map_field)?;
        if !(0.0..1.0).contains(&self.eccentricity) {
            return Err(invalid("orbit.eccentricity", "must be in [0, 1)"));
        }
        for (field, value) in [
            ("orbit.inclination_rad", self.inclination_rad),
            ("orbit.raan_rad", self.raan_rad),
            ("orbit.arg_perigee_rad", self.arg_perigee_rad),
            ("orbit.mean_anomaly_rad", self.mean_anomaly_rad),
            ("orbit.epoch_j2000_s", self.epoch_j2000_s),
            ("orbit.clock_bias_s", self.clock_bias_s),
            ("orbit.clock_drift_s_s", self.clock_drift_s_s),
        ] {
            validate::finite(value, field).map_err(map_field)?;
        }
        Ok(())
    }
}

/// Per-constellation observable and carrier selection.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScenarioSignal {
    /// Constellation this row applies to.
    pub system: GnssSystem,
    /// RINEX code observable, for example `C1C`.
    pub code_observable: String,
    /// RINEX carrier phase observable, for example `L1C`.
    pub phase_observable: String,
    /// RINEX Doppler observable, for example `D1C`.
    pub doppler_observable: String,
    /// Carrier frequency in hertz.
    pub carrier_hz: f64,
    /// Constant carrier-phase ambiguity in cycles.
    pub carrier_phase_bias_cycles: f64,
}

impl ScenarioSignal {
    /// Build a GPS L1 C/A style signal row for one constellation.
    pub fn l1_ca(system: GnssSystem) -> Self {
        Self {
            system,
            code_observable: "C1C".to_string(),
            phase_observable: "L1C".to_string(),
            doppler_observable: "D1C".to_string(),
            carrier_hz: F_L1_HZ,
            carrier_phase_bias_cycles: 0.0,
        }
    }

    /// Validate the signal row.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        validate_code(&self.code_observable, "signal.code_observable", b'C')?;
        validate_code(&self.phase_observable, "signal.phase_observable", b'L')?;
        validate_code(&self.doppler_observable, "signal.doppler_observable", b'D')?;
        validate::finite_positive(self.carrier_hz, "signal.carrier_hz").map_err(map_field)?;
        validate::finite(
            self.carrier_phase_bias_cycles,
            "signal.carrier_phase_bias_cycles",
        )
        .map_err(map_field)?;
        Ok(())
    }
}

/// Independent error-budget switches and parameters.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScenarioErrorBudget {
    /// Receiver clock model. Its output contributes with positive range sign.
    pub receiver_clock: ScenarioClockModel,
    /// Satellite clock model. Its output contributes with negative range sign.
    pub satellite_clock: ScenarioClockModel,
    /// Ionosphere range-delay model.
    pub ionosphere: ScenarioIonosphereModel,
    /// Troposphere range-delay model.
    pub troposphere: ScenarioTroposphereModel,
    /// Thermal noise by observable.
    pub thermal_noise: ScenarioThermalNoise,
    /// One-path specular multipath model.
    pub multipath: ScenarioSpecularMultipath,
    /// Minimum topocentric elevation in degrees.
    pub elevation_mask_deg: f64,
}

impl Default for ScenarioErrorBudget {
    fn default() -> Self {
        Self {
            receiver_clock: ScenarioClockModel::disabled(),
            satellite_clock: ScenarioClockModel::disabled(),
            ionosphere: ScenarioIonosphereModel::Off,
            troposphere: ScenarioTroposphereModel::Off,
            thermal_noise: ScenarioThermalNoise::disabled(),
            multipath: ScenarioSpecularMultipath::disabled(),
            elevation_mask_deg: 0.0,
        }
    }
}

impl ScenarioErrorBudget {
    /// Validate all budget fields.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        self.receiver_clock
            .validate("error_budget.receiver_clock")?;
        self.satellite_clock
            .validate("error_budget.satellite_clock")?;
        self.ionosphere.validate()?;
        self.troposphere.validate()?;
        self.thermal_noise.validate()?;
        self.multipath.validate()?;
        validate::finite(self.elevation_mask_deg, "error_budget.elevation_mask_deg")
            .map_err(map_field)?;
        if !(-90.0..=90.0).contains(&self.elevation_mask_deg) {
            return Err(invalid(
                "error_budget.elevation_mask_deg",
                "must be in [-90, 90]",
            ));
        }
        Ok(())
    }
}

/// Receiver or satellite clock model with IEEE-1139 coefficient order.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScenarioClockModel {
    /// Whether this clock term is active.
    pub enabled: bool,
    /// Constant clock offset, seconds.
    pub bias_s: f64,
    /// Linear clock drift, seconds per second.
    pub drift_s_s: f64,
    /// Power-law coefficients `[h_-2, h_-1, h_0, h_1, h_2]`.
    pub power_law_coefficients: [f64; 5],
}

impl ScenarioClockModel {
    /// Disabled zero clock model.
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            bias_s: 0.0,
            drift_s_s: 0.0,
            power_law_coefficients: [0.0; 5],
        }
    }

    /// Validate finite non-negative coefficient fields.
    pub fn validate(&self, prefix: &'static str) -> Result<(), ScenarioError> {
        validate::finite(self.bias_s, prefix).map_err(map_field)?;
        validate::finite(self.drift_s_s, prefix).map_err(map_field)?;
        for &coefficient in &self.power_law_coefficients {
            validate::finite(coefficient, prefix).map_err(map_field)?;
            if coefficient < 0.0 {
                return Err(invalid(
                    prefix,
                    "power-law coefficients must be non-negative",
                ));
            }
        }
        Ok(())
    }
}

/// Ionosphere model selection.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScenarioIonosphereModel {
    /// No ionosphere delay.
    Off,
    /// Broadcast Klobuchar model, in the SPP operation order.
    ///
    /// The simulation takes this one set, scaled from L1, for the satellites of every
    /// system, also where the ephemeris source holds a navigation product with sets of
    /// other systems. A solve of the simulated observations over such a product takes
    /// those sets. To solve with this one alone, state it as the `gps` set in
    /// [`NequickGArithmeticSource::with_broadcast_ionosphere`](crate::spp::NequickGArithmeticSource::with_broadcast_ionosphere)
    /// and leave the other sets there and in the inputs at `None`.
    Klobuchar {
        /// Alpha coefficients.
        alpha: [f64; 4],
        /// Beta coefficients.
        beta: [f64; 4],
    },
    /// Supplied IONEX grid product evaluated by the existing IONEX machinery.
    SuppliedIonex {
        /// Declared IONEX product identity.
        source: ScenarioExternalProduct,
    },
}

impl ScenarioIonosphereModel {
    /// Validate model coefficients.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        match self {
            Self::Off => Ok(()),
            Self::Klobuchar { alpha, beta } => {
                validate::finite_slice(alpha, "error_budget.ionosphere.alpha")
                    .map_err(map_field)?;
                validate::finite_slice(beta, "error_budget.ionosphere.beta").map_err(map_field)?;
                Ok(())
            }
            Self::SuppliedIonex { source } => {
                source.validate("error_budget.ionosphere.source")?;
                if source.kind != ScenarioExternalProductKind::Ionex {
                    return Err(invalid(
                        "error_budget.ionosphere.source.kind",
                        "must be ionex",
                    ));
                }
                Ok(())
            }
        }
    }

    fn corrections(&self) -> Corrections {
        Corrections {
            ionosphere: matches!(self, Self::Klobuchar { .. }),
            troposphere: false,
        }
    }

    fn coefficients(&self) -> KlobucharCoeffs {
        match self {
            Self::Off => KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [0.0; 4],
            },
            Self::Klobuchar { alpha, beta } => KlobucharCoeffs {
                alpha: *alpha,
                beta: *beta,
            },
            Self::SuppliedIonex { .. } => KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [0.0; 4],
            },
        }
    }
}

/// Troposphere model selection.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScenarioTroposphereModel {
    /// No troposphere delay.
    Off,
    /// Saastamoinen zenith delay with Niell mapping through the SPP path.
    SaastamoinenNiell {
        /// Surface pressure in hPa.
        pressure_hpa: f64,
        /// Surface temperature in kelvin.
        temperature_k: f64,
        /// Relative humidity fraction in `[0, 1]`.
        relative_humidity: f64,
    },
}

impl ScenarioTroposphereModel {
    /// Validate model parameters.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        match self {
            Self::Off => Ok(()),
            Self::SaastamoinenNiell {
                pressure_hpa,
                temperature_k,
                relative_humidity,
            } => {
                validate::finite_positive(*pressure_hpa, "error_budget.troposphere.pressure_hpa")
                    .map_err(map_field)?;
                validate::finite_positive(*temperature_k, "error_budget.troposphere.temperature_k")
                    .map_err(map_field)?;
                validate::finite(
                    *relative_humidity,
                    "error_budget.troposphere.relative_humidity",
                )
                .map_err(map_field)?;
                if !(0.0..=1.0).contains(relative_humidity) {
                    return Err(invalid(
                        "error_budget.troposphere.relative_humidity",
                        "must be in [0, 1]",
                    ));
                }
                Ok(())
            }
        }
    }

    fn corrections(self) -> Corrections {
        Corrections {
            ionosphere: false,
            troposphere: matches!(self, Self::SaastamoinenNiell { .. }),
        }
    }

    fn surface_met(self) -> SurfaceMet {
        match self {
            Self::Off => SurfaceMet::default(),
            Self::SaastamoinenNiell {
                pressure_hpa,
                temperature_k,
                relative_humidity,
            } => SurfaceMet {
                pressure_hpa,
                temperature_k,
                relative_humidity,
            },
        }
    }
}

/// Thermal noise standard deviations.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScenarioThermalNoise {
    /// Whether thermal noise is active.
    pub enabled: bool,
    /// Pseudorange standard deviation in meters.
    pub pseudorange_sigma_m: f64,
    /// Carrier phase standard deviation in meters.
    pub carrier_phase_sigma_m: f64,
    /// Doppler standard deviation in hertz.
    pub doppler_sigma_hz: f64,
}

impl ScenarioThermalNoise {
    /// Disabled zero-noise model.
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            pseudorange_sigma_m: 0.0,
            carrier_phase_sigma_m: 0.0,
            doppler_sigma_hz: 0.0,
        }
    }

    /// Validate non-negative finite standard deviations.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        for (field, value) in [
            (
                "error_budget.thermal_noise.pseudorange_sigma_m",
                self.pseudorange_sigma_m,
            ),
            (
                "error_budget.thermal_noise.carrier_phase_sigma_m",
                self.carrier_phase_sigma_m,
            ),
            (
                "error_budget.thermal_noise.doppler_sigma_hz",
                self.doppler_sigma_hz,
            ),
        ] {
            validate::finite(value, field).map_err(map_field)?;
            if value < 0.0 {
                return Err(invalid(field, "must be non-negative"));
            }
        }
        Ok(())
    }
}

/// One-path specular multipath model.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScenarioSpecularMultipath {
    /// Whether multipath is active.
    pub enabled: bool,
    /// Code-range amplitude in meters.
    pub amplitude_m: f64,
    /// Reflector height above the antenna phase center, meters.
    pub reflector_height_m: f64,
    /// Phase offset in radians.
    pub phase_rad: f64,
}

impl ScenarioSpecularMultipath {
    /// Disabled zero-multipath model.
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            amplitude_m: 0.0,
            reflector_height_m: 0.0,
            phase_rad: 0.0,
        }
    }

    /// Validate finite non-negative amplitude and height.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        for (field, value) in [
            ("error_budget.multipath.amplitude_m", self.amplitude_m),
            (
                "error_budget.multipath.reflector_height_m",
                self.reflector_height_m,
            ),
            ("error_budget.multipath.phase_rad", self.phase_rad),
        ] {
            validate::finite(value, field).map_err(map_field)?;
        }
        if self.amplitude_m < 0.0 || self.reflector_height_m < 0.0 {
            return Err(invalid(
                "error_budget.multipath",
                "amplitude and reflector height must be non-negative",
            ));
        }
        Ok(())
    }
}

/// Receiver truth state for one epoch.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SyntheticReceiverTruth {
    /// Receive epoch, seconds since J2000.
    pub t_rx_j2000_s: f64,
    /// Receiver ECEF position in meters.
    pub position_ecef_m: [f64; 3],
    /// Receiver ECEF velocity in meters per second.
    pub velocity_ecef_m_s: [f64; 3],
    /// Receiver clock contribution in meters.
    pub clock_m: f64,
    /// Receiver clock range-rate contribution in meters per second.
    pub clock_rate_m_s: f64,
}

/// Contiguous synthetic observable arrays.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SyntheticObservableArrays {
    /// Start index of each epoch in every per-observation array.
    pub epoch_offsets: Vec<usize>,
    /// Epoch index for each observation.
    pub epoch_index: Vec<usize>,
    /// Satellite id for each observation.
    pub satellite_id: Vec<GnssSatelliteId>,
    /// Code observable label for each observation.
    pub code_observable: Vec<String>,
    /// Carrier phase observable label for each observation.
    pub phase_observable: Vec<String>,
    /// Doppler observable label for each observation.
    pub doppler_observable: Vec<String>,
    /// Carrier frequency in hertz for each observation.
    pub carrier_hz: Vec<f64>,
    /// Synthetic code pseudorange in meters.
    pub pseudorange_m: Vec<f64>,
    /// Synthetic carrier phase in cycles.
    pub carrier_phase_cycles: Vec<f64>,
    /// Synthetic Doppler shift in hertz.
    pub doppler_hz: Vec<f64>,
}

impl SyntheticObservableArrays {
    fn new(epoch_count: usize) -> Result<Self, GridError> {
        Ok(Self {
            epoch_offsets: reserved(epoch_count.saturating_add(1))?,
            epoch_index: Vec::new(),
            satellite_id: Vec::new(),
            code_observable: Vec::new(),
            phase_observable: Vec::new(),
            doppler_observable: Vec::new(),
            carrier_hz: Vec::new(),
            pseudorange_m: Vec::new(),
            carrier_phase_cycles: Vec::new(),
            doppler_hz: Vec::new(),
        })
    }

    /// Make room for one more observation in every column.
    fn reserve_observation(&mut self) -> Result<(), GridError> {
        reserve_one(&mut self.epoch_index)?;
        reserve_one(&mut self.satellite_id)?;
        reserve_one(&mut self.code_observable)?;
        reserve_one(&mut self.phase_observable)?;
        reserve_one(&mut self.doppler_observable)?;
        reserve_one(&mut self.carrier_hz)?;
        reserve_one(&mut self.pseudorange_m)?;
        reserve_one(&mut self.carrier_phase_cycles)?;
        reserve_one(&mut self.doppler_hz)?;
        Ok(())
    }

    fn len(&self) -> usize {
        self.pseudorange_m.len()
    }
}

/// Per-observation ground-truth term arrays.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SyntheticTermArrays {
    /// Geometric range in meters.
    pub geometric_range_m: Vec<f64>,
    /// Nominal ephemeris satellite-clock contribution in meters.
    pub satellite_clock_m: Vec<f64>,
    /// Receiver-clock contribution in meters.
    pub receiver_clock_m: Vec<f64>,
    /// Injected satellite-clock contribution in meters.
    pub satellite_clock_error_m: Vec<f64>,
    /// Ionospheric code delay in meters.
    pub ionosphere_m: Vec<f64>,
    /// Tropospheric delay in meters.
    pub troposphere_m: Vec<f64>,
    /// Thermal code noise in meters.
    pub thermal_noise_m: Vec<f64>,
    /// Specular code multipath in meters.
    pub multipath_m: Vec<f64>,
    /// Core quantization contribution in meters. This is zero before explicit serialization.
    pub quantization_m: Vec<f64>,
    /// Carrier geometric range contribution in cycles.
    pub carrier_phase_geometric_cycles: Vec<f64>,
    /// Carrier receiver-clock contribution in cycles.
    pub carrier_phase_receiver_clock_cycles: Vec<f64>,
    /// Carrier nominal satellite-clock contribution in cycles.
    pub carrier_phase_satellite_clock_cycles: Vec<f64>,
    /// Carrier injected satellite-clock contribution in cycles.
    pub carrier_phase_satellite_clock_error_cycles: Vec<f64>,
    /// Carrier ionosphere contribution in cycles.
    pub carrier_phase_ionosphere_cycles: Vec<f64>,
    /// Carrier troposphere contribution in cycles.
    pub carrier_phase_troposphere_cycles: Vec<f64>,
    /// Carrier thermal-noise contribution in cycles.
    pub carrier_phase_thermal_noise_cycles: Vec<f64>,
    /// Constant carrier-phase ambiguity contribution in cycles.
    pub carrier_phase_bias_cycles: Vec<f64>,
    /// Core carrier quantization contribution in cycles. This is zero before explicit serialization.
    pub carrier_phase_quantization_cycles: Vec<f64>,
    /// Doppler contribution from satellite line-of-sight motion in hertz.
    pub doppler_satellite_motion_hz: Vec<f64>,
    /// Doppler contribution from receiver line-of-sight motion in hertz.
    pub doppler_receiver_motion_hz: Vec<f64>,
    /// Doppler contribution from nominal ephemeris satellite-clock rate in hertz.
    pub doppler_satellite_clock_hz: Vec<f64>,
    /// Doppler contribution from receiver-clock rate in hertz.
    pub doppler_receiver_clock_hz: Vec<f64>,
    /// Doppler contribution from injected satellite-clock rate in hertz.
    pub doppler_satellite_clock_error_hz: Vec<f64>,
    /// Doppler thermal-noise contribution in hertz.
    pub doppler_thermal_noise_hz: Vec<f64>,
    /// Core Doppler quantization contribution in hertz. This is zero before explicit serialization.
    pub doppler_quantization_hz: Vec<f64>,
}

impl SyntheticTermArrays {
    fn new() -> Self {
        Self {
            geometric_range_m: Vec::new(),
            satellite_clock_m: Vec::new(),
            receiver_clock_m: Vec::new(),
            satellite_clock_error_m: Vec::new(),
            ionosphere_m: Vec::new(),
            troposphere_m: Vec::new(),
            thermal_noise_m: Vec::new(),
            multipath_m: Vec::new(),
            quantization_m: Vec::new(),
            carrier_phase_geometric_cycles: Vec::new(),
            carrier_phase_receiver_clock_cycles: Vec::new(),
            carrier_phase_satellite_clock_cycles: Vec::new(),
            carrier_phase_satellite_clock_error_cycles: Vec::new(),
            carrier_phase_ionosphere_cycles: Vec::new(),
            carrier_phase_troposphere_cycles: Vec::new(),
            carrier_phase_thermal_noise_cycles: Vec::new(),
            carrier_phase_bias_cycles: Vec::new(),
            carrier_phase_quantization_cycles: Vec::new(),
            doppler_satellite_motion_hz: Vec::new(),
            doppler_receiver_motion_hz: Vec::new(),
            doppler_satellite_clock_hz: Vec::new(),
            doppler_receiver_clock_hz: Vec::new(),
            doppler_satellite_clock_error_hz: Vec::new(),
            doppler_thermal_noise_hz: Vec::new(),
            doppler_quantization_hz: Vec::new(),
        }
    }

    /// Make room for one more observation in every column.
    fn reserve_observation(&mut self) -> Result<(), GridError> {
        reserve_one(&mut self.geometric_range_m)?;
        reserve_one(&mut self.satellite_clock_m)?;
        reserve_one(&mut self.receiver_clock_m)?;
        reserve_one(&mut self.satellite_clock_error_m)?;
        reserve_one(&mut self.ionosphere_m)?;
        reserve_one(&mut self.troposphere_m)?;
        reserve_one(&mut self.thermal_noise_m)?;
        reserve_one(&mut self.multipath_m)?;
        reserve_one(&mut self.quantization_m)?;
        reserve_one(&mut self.carrier_phase_geometric_cycles)?;
        reserve_one(&mut self.carrier_phase_receiver_clock_cycles)?;
        reserve_one(&mut self.carrier_phase_satellite_clock_cycles)?;
        reserve_one(&mut self.carrier_phase_satellite_clock_error_cycles)?;
        reserve_one(&mut self.carrier_phase_ionosphere_cycles)?;
        reserve_one(&mut self.carrier_phase_troposphere_cycles)?;
        reserve_one(&mut self.carrier_phase_thermal_noise_cycles)?;
        reserve_one(&mut self.carrier_phase_bias_cycles)?;
        reserve_one(&mut self.carrier_phase_quantization_cycles)?;
        reserve_one(&mut self.doppler_satellite_motion_hz)?;
        reserve_one(&mut self.doppler_receiver_motion_hz)?;
        reserve_one(&mut self.doppler_satellite_clock_hz)?;
        reserve_one(&mut self.doppler_receiver_clock_hz)?;
        reserve_one(&mut self.doppler_satellite_clock_error_hz)?;
        reserve_one(&mut self.doppler_thermal_noise_hz)?;
        reserve_one(&mut self.doppler_quantization_hz)?;
        Ok(())
    }

    fn push(&mut self, terms: ObservationTerms) {
        self.geometric_range_m.push(terms.geometric_range_m);
        self.satellite_clock_m.push(terms.satellite_clock_m);
        self.receiver_clock_m.push(terms.receiver_clock_m);
        self.satellite_clock_error_m
            .push(terms.satellite_clock_error_m);
        self.ionosphere_m.push(terms.ionosphere_m);
        self.troposphere_m.push(terms.troposphere_m);
        self.thermal_noise_m.push(terms.thermal_noise_m);
        self.multipath_m.push(terms.multipath_m);
        self.quantization_m.push(terms.quantization_m);
        self.carrier_phase_geometric_cycles
            .push(terms.carrier_phase_geometric_cycles);
        self.carrier_phase_receiver_clock_cycles
            .push(terms.carrier_phase_receiver_clock_cycles);
        self.carrier_phase_satellite_clock_cycles
            .push(terms.carrier_phase_satellite_clock_cycles);
        self.carrier_phase_satellite_clock_error_cycles
            .push(terms.carrier_phase_satellite_clock_error_cycles);
        self.carrier_phase_ionosphere_cycles
            .push(terms.carrier_phase_ionosphere_cycles);
        self.carrier_phase_troposphere_cycles
            .push(terms.carrier_phase_troposphere_cycles);
        self.carrier_phase_thermal_noise_cycles
            .push(terms.carrier_phase_thermal_noise_cycles);
        self.carrier_phase_bias_cycles
            .push(terms.carrier_phase_bias_cycles);
        self.carrier_phase_quantization_cycles
            .push(terms.carrier_phase_quantization_cycles);
        self.doppler_satellite_motion_hz
            .push(terms.doppler_satellite_motion_hz);
        self.doppler_receiver_motion_hz
            .push(terms.doppler_receiver_motion_hz);
        self.doppler_satellite_clock_hz
            .push(terms.doppler_satellite_clock_hz);
        self.doppler_receiver_clock_hz
            .push(terms.doppler_receiver_clock_hz);
        self.doppler_satellite_clock_error_hz
            .push(terms.doppler_satellite_clock_error_hz);
        self.doppler_thermal_noise_hz
            .push(terms.doppler_thermal_noise_hz);
        self.doppler_quantization_hz
            .push(terms.doppler_quantization_hz);
    }

    /// Sum the pseudorange terms for one observation in the generator order.
    pub fn pseudorange_sum_m(&self, index: usize) -> Option<f64> {
        let mut value = *self.geometric_range_m.get(index)?;
        value += *self.receiver_clock_m.get(index)?;
        value += *self.satellite_clock_m.get(index)?;
        value += *self.satellite_clock_error_m.get(index)?;
        value += *self.ionosphere_m.get(index)?;
        value += *self.troposphere_m.get(index)?;
        value += *self.thermal_noise_m.get(index)?;
        value += *self.multipath_m.get(index)?;
        value += *self.quantization_m.get(index)?;
        Some(value)
    }

    /// Sum the carrier-phase terms for one observation in the generator order.
    pub fn carrier_phase_sum_cycles(&self, index: usize) -> Option<f64> {
        let mut value = *self.carrier_phase_geometric_cycles.get(index)?;
        value += *self.carrier_phase_receiver_clock_cycles.get(index)?;
        value += *self.carrier_phase_satellite_clock_cycles.get(index)?;
        value += *self.carrier_phase_satellite_clock_error_cycles.get(index)?;
        value += *self.carrier_phase_ionosphere_cycles.get(index)?;
        value += *self.carrier_phase_troposphere_cycles.get(index)?;
        value += *self.carrier_phase_thermal_noise_cycles.get(index)?;
        value += *self.carrier_phase_bias_cycles.get(index)?;
        value += *self.carrier_phase_quantization_cycles.get(index)?;
        Some(value)
    }

    /// Sum the Doppler terms for one observation in the generator order.
    pub fn doppler_sum_hz(&self, index: usize) -> Option<f64> {
        let mut value = *self.doppler_satellite_motion_hz.get(index)?;
        value += *self.doppler_receiver_motion_hz.get(index)?;
        value += *self.doppler_satellite_clock_hz.get(index)?;
        value += *self.doppler_receiver_clock_hz.get(index)?;
        value += *self.doppler_satellite_clock_error_hz.get(index)?;
        value += *self.doppler_thermal_noise_hz.get(index)?;
        value += *self.doppler_quantization_hz.get(index)?;
        Some(value)
    }
}

/// Complete synthetic observation output.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SyntheticObservationSet {
    /// Scenario schema version used to produce this output.
    pub schema_version: u32,
    /// Engine version used to produce this output.
    pub engine_version: String,
    /// Seed used to produce this output.
    pub seed: u64,
    /// Receiver truth, one row per epoch.
    pub receiver_truth: Vec<SyntheticReceiverTruth>,
    /// Contiguous observable arrays.
    pub observations: SyntheticObservableArrays,
    /// Per-observation term decomposition.
    pub truth_terms: SyntheticTermArrays,
}

impl SyntheticObservationSet {
    /// Number of synthetic observations.
    pub fn observation_count(&self) -> usize {
        self.observations.len()
    }

    /// Deterministic FNV-1a fingerprint over output bits.
    ///
    /// The fingerprint covers [`Self::engine_version`], which contains the version of
    /// this crate. The same scenario therefore has another fingerprint in another
    /// version of the crate, even with the same observations. Compare fingerprints of
    /// one version only.
    pub fn determinism_fingerprint(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        hash_u64(&mut hash, self.schema_version as u64);
        hash_u64(&mut hash, self.seed);
        for byte in self.engine_version.as_bytes() {
            hash_u64(&mut hash, u64::from(*byte));
        }
        for state in &self.receiver_truth {
            hash_f64(&mut hash, state.t_rx_j2000_s);
            for value in state.position_ecef_m {
                hash_f64(&mut hash, value);
            }
            for value in state.velocity_ecef_m_s {
                hash_f64(&mut hash, value);
            }
            hash_f64(&mut hash, state.clock_m);
            hash_f64(&mut hash, state.clock_rate_m_s);
        }
        for &epoch_offset in &self.observations.epoch_offsets {
            hash_u64(&mut hash, epoch_offset as u64);
        }
        for index in 0..self.observation_count() {
            hash_u64(&mut hash, self.observations.epoch_index[index] as u64);
            hash_u64(
                &mut hash,
                satellite_hash(self.observations.satellite_id[index]),
            );
            hash_str(&mut hash, &self.observations.code_observable[index]);
            hash_str(&mut hash, &self.observations.phase_observable[index]);
            hash_str(&mut hash, &self.observations.doppler_observable[index]);
            hash_f64(&mut hash, self.observations.carrier_hz[index]);
            hash_f64(&mut hash, self.observations.pseudorange_m[index]);
            hash_f64(&mut hash, self.observations.carrier_phase_cycles[index]);
            hash_f64(&mut hash, self.observations.doppler_hz[index]);
            hash_f64(&mut hash, self.truth_terms.geometric_range_m[index]);
            hash_f64(&mut hash, self.truth_terms.satellite_clock_m[index]);
            hash_f64(&mut hash, self.truth_terms.receiver_clock_m[index]);
            hash_f64(&mut hash, self.truth_terms.satellite_clock_error_m[index]);
            hash_f64(&mut hash, self.truth_terms.ionosphere_m[index]);
            hash_f64(&mut hash, self.truth_terms.troposphere_m[index]);
            hash_f64(&mut hash, self.truth_terms.thermal_noise_m[index]);
            hash_f64(&mut hash, self.truth_terms.multipath_m[index]);
            hash_f64(&mut hash, self.truth_terms.quantization_m[index]);
            hash_f64(
                &mut hash,
                self.truth_terms.carrier_phase_geometric_cycles[index],
            );
            hash_f64(
                &mut hash,
                self.truth_terms.carrier_phase_receiver_clock_cycles[index],
            );
            hash_f64(
                &mut hash,
                self.truth_terms.carrier_phase_satellite_clock_cycles[index],
            );
            hash_f64(
                &mut hash,
                self.truth_terms.carrier_phase_satellite_clock_error_cycles[index],
            );
            hash_f64(
                &mut hash,
                self.truth_terms.carrier_phase_ionosphere_cycles[index],
            );
            hash_f64(
                &mut hash,
                self.truth_terms.carrier_phase_troposphere_cycles[index],
            );
            hash_f64(
                &mut hash,
                self.truth_terms.carrier_phase_thermal_noise_cycles[index],
            );
            hash_f64(&mut hash, self.truth_terms.carrier_phase_bias_cycles[index]);
            hash_f64(
                &mut hash,
                self.truth_terms.carrier_phase_quantization_cycles[index],
            );
            hash_f64(
                &mut hash,
                self.truth_terms.doppler_satellite_motion_hz[index],
            );
            hash_f64(
                &mut hash,
                self.truth_terms.doppler_receiver_motion_hz[index],
            );
            hash_f64(
                &mut hash,
                self.truth_terms.doppler_satellite_clock_hz[index],
            );
            hash_f64(&mut hash, self.truth_terms.doppler_receiver_clock_hz[index]);
            hash_f64(
                &mut hash,
                self.truth_terms.doppler_satellite_clock_error_hz[index],
            );
            hash_f64(&mut hash, self.truth_terms.doppler_thermal_noise_hz[index]);
            hash_f64(&mut hash, self.truth_terms.doppler_quantization_hz[index]);
        }
        hash
    }

    /// Build an in-core RINEX observation product from the synthetic arrays.
    ///
    /// Its numbers are rounded to the digits of their RINEX fields:
    /// observations to 0.001, the approximate position to 0.1 mm and the epochs
    /// to 0.1 microseconds. The arrays keep the unrounded values. The header
    /// states the interval between the first two epochs if it is a whole number
    /// of milliseconds, and otherwise none.
    pub fn to_rinex_observation_file(&self) -> RinexObs {
        let obs_codes = self.rinex_obs_codes();
        let mut epochs = Vec::with_capacity(self.receiver_truth.len());
        for epoch_index in 0..self.receiver_truth.len() {
            let start = self.observations.epoch_offsets[epoch_index];
            let end = self.observations.epoch_offsets[epoch_index + 1];
            let mut sats = BTreeMap::new();
            for obs_index in start..end {
                let sat = self.observations.satellite_id[obs_index];
                let codes = obs_codes.get(&sat.system).expect("system code list exists");
                let values = sats.entry(sat).or_insert_with(|| {
                    vec![
                        ObsValue {
                            value: None,
                            lli: None,
                            ssi: None,
                        };
                        codes.len()
                    ]
                });
                set_obs_value(
                    values,
                    codes,
                    &self.observations.code_observable[obs_index],
                    round_rinex(self.observations.pseudorange_m[obs_index]),
                );
                set_obs_value(
                    values,
                    codes,
                    &self.observations.phase_observable[obs_index],
                    round_rinex(self.observations.carrier_phase_cycles[obs_index]),
                );
                set_obs_value(
                    values,
                    codes,
                    &self.observations.doppler_observable[obs_index],
                    round_rinex(self.observations.doppler_hz[obs_index]),
                );
            }
            epochs.push(ObsEpoch {
                epoch: Some(obs_epoch_time(
                    self.receiver_truth[epoch_index].t_rx_j2000_s,
                )),
                flag: 0,
                rcv_clock_offset_s: None,
                epoch_picoseconds: None,
                declared_record_count: sats.len(),
                special_records: Vec::new(),
                sats,
                cycle_slips: BTreeMap::new(),
            });
        }

        let first = self
            .receiver_truth
            .first()
            .map(|state| (obs_epoch_time(state.t_rx_j2000_s), TimeScale::Gpst));
        let last = self
            .receiver_truth
            .last()
            .map(|state| (obs_epoch_time(state.t_rx_j2000_s), TimeScale::Gpst));
        let approx_position_m = self
            .receiver_truth
            .first()
            .map(|state| state.position_ecef_m.map(round_rinex_position));

        RinexObs {
            header: ObsHeader {
                version: 3.05,
                approx_position_m,
                antenna_delta_hen_m: None,
                declared_obs_codes: obs_codes.clone(),
                obs_codes,
                rinex2_types: Vec::new(),
                rinex2_system: None,
                program_run_by_date: Some(PgmRunByDate {
                    program: "SIDEREON-SCENARIO".to_string(),
                    run_by: "sidereon-core".to_string(),
                    date: "SCENARIO-V1".to_string(),
                }),
                comments: vec![
                    "Synthetic observations from sidereon-core scenario engine".to_string()
                ],
                marker_number: None,
                marker_type: Some("SIMULATED".to_string()),
                observer: None,
                agency: None,
                receiver: None,
                antenna: None,
                interval_s: self
                    .receiver_truth
                    .windows(2)
                    .next()
                    .and_then(|pair| rinex_interval_s(pair[0].t_rx_j2000_s, pair[1].t_rx_j2000_s)),
                time_of_first_obs: first,
                time_of_last_obs: last,
                n_satellites: Some(
                    self.observations
                        .satellite_id
                        .iter()
                        .copied()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len(),
                ),
                prn_obs_counts: BTreeMap::new(),
                phase_shifts: Vec::new(),
                scale_factors: Vec::new(),
                glonass_slots: BTreeMap::new(),
                glonass_cod_phs_bis: None,
                signal_strength_unit: None,
                leap_seconds: None,
                marker_name: Some("SYNTHETIC".to_string()),
                unretained_header_labels: Vec::new(),
            },
            epochs,
            skipped_records: 0,
        }
    }

    /// Serialize the synthetic observations to RINEX OBS text.
    ///
    /// # Errors
    ///
    /// Returns [`crate::rinex_obs::RinexObsWriteError`] when the observation
    /// product would not read back as itself, for example a value its column
    /// cannot hold exactly.
    pub fn to_rinex_string(&self) -> Result<String, crate::rinex_obs::RinexObsWriteError> {
        self.to_rinex_observation_file().to_rinex_string()
    }

    /// Build SPP observations for one epoch from the pseudorange arrays.
    pub fn spp_observations_for_epoch(&self, epoch_index: usize) -> Vec<crate::spp::Observation> {
        let Some((&start, &end)) = self
            .observations
            .epoch_offsets
            .get(epoch_index)
            .zip(self.observations.epoch_offsets.get(epoch_index + 1))
        else {
            return Vec::new();
        };
        let mut by_sat = BTreeMap::new();
        for index in start..end {
            by_sat
                .entry(self.observations.satellite_id[index])
                .or_insert(self.observations.pseudorange_m[index]);
        }
        by_sat
            .into_iter()
            .map(|(satellite_id, pseudorange_m)| crate::spp::Observation {
                satellite_id,
                pseudorange_m,
            })
            .collect()
    }

    fn rinex_obs_codes(&self) -> BTreeMap<GnssSystem, Vec<String>> {
        let mut codes: BTreeMap<GnssSystem, Vec<String>> = BTreeMap::new();
        for index in 0..self.observation_count() {
            let system = self.observations.satellite_id[index].system;
            let list = codes.entry(system).or_default();
            push_unique_code(list, &self.observations.code_observable[index]);
            push_unique_code(list, &self.observations.phase_observable[index]);
            push_unique_code(list, &self.observations.doppler_observable[index]);
        }
        codes
    }
}

/// Already loaded ephemeris source paired with its scenario identity.
#[derive(Debug)]
pub struct DeclaredScenarioSource<'a, E: ?Sized> {
    source: &'a E,
    identity: ScenarioExternalProduct,
}

impl<'a, E: ?Sized> DeclaredScenarioSource<'a, E> {
    /// Pair an in-memory ephemeris source with the identity declared by a scenario.
    pub fn new(source: &'a E, identity: ScenarioExternalProduct) -> Self {
        Self { source, identity }
    }

    /// Declared identity for this source.
    pub fn identity(&self) -> &ScenarioExternalProduct {
        &self.identity
    }

    /// Wrapped ephemeris source.
    pub fn source(&self) -> &'a E {
        self.source
    }
}

impl<E: EphemerisSource + ?Sized> EphemerisSource for DeclaredScenarioSource<'_, E> {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        EphemerisSource::extrapolates_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.source
            .beidou_spp_group_delay_s(sat, selection_epoch, code, nominal_delay_s)
    }

    fn beidou_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&crate::astro::time::ExactEpochQuery>,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.source.beidou_spp_group_delay_for_state_s(
            sat,
            state_j2000_s,
            state_epoch,
            selection_epoch,
            code,
            nominal_delay_s,
        )
    }

    fn try_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&crate::astro::time::ExactEpochQuery>,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Result<Option<f64>, crate::Error> {
        self.source.try_spp_group_delay_for_state_s(
            sat,
            state_j2000_s,
            state_epoch,
            selection_epoch,
            code,
            nominal_delay_s,
        )
    }

    fn try_transmit_epoch_clock_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        self.source
            .try_transmit_epoch_clock_for_code_at_epoch_query(sat, epoch, selection_epoch, code)
    }

    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        self.source
            .try_position_clock_code_delay_selected_at_epoch_query(
                sat,
                epoch,
                selection_epoch,
                code,
            )
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        self.source
            .try_position_clock_code_delay_at_j2000_s(sat, t_j2000_s, code)
    }

    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> f64 {
        self.source.ephemeris_variance_for_code_at_epoch_query(
            sat,
            state_epoch,
            selection_epoch,
            code,
        )
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        self.source.beidou_spp_carrier_hz()
    }

    fn beidou_klobuchar_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> Option<crate::spp::KlobucharCoeffs> {
        self.source.beidou_klobuchar_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn broadcast_ionosphere_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> crate::spp::BroadcastIonosphere {
        self.source
            .broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn sbas_iono_grid_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> Option<crate::sbas::SbasIonoGrid> {
        self.source.sbas_iono_grid_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn nequick_g_arithmetic(&self) -> crate::ionex::NequickGArithmetic {
        self.source.nequick_g_arithmetic()
    }

    fn supports_rtklib_precise_state(&self) -> bool {
        self.source.supports_rtklib_precise_state()
    }

    fn rtklib_precise_state(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::RtklibEpoch,
    ) -> Result<Option<crate::spp::RtklibPreciseState>, crate::spp::SppError> {
        self.source.rtklib_precise_state(sat, epoch)
    }

    fn supports_rtklib_precise_spp(&self) -> bool {
        self.source.supports_rtklib_precise_spp()
    }

    fn try_rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: crate::astro::time::RtklibEpoch,
        pseudorange_m: f64,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.source
            .try_rtklib_placed_satellite(sat, receive_epoch, pseudorange_m)
    }

    fn try_rtklib_placed_satellite_for_code(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: crate::astro::time::RtklibEpoch,
        pseudorange_m: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.source
            .try_rtklib_placed_satellite_for_code(sat, receive_epoch, pseudorange_m, code)
    }

    fn ssr_correction_source(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        self.source.ssr_correction_source()
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        self.source.query_time_scale()
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.source.position_clock_at_j2000_s(sat, t_j2000_s)
    }
    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        EphemerisSource::single_frequency_group_delay_s(self.source, sat, t_j2000_s)
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        EphemerisSource::position_clock_group_delay_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn clock_relativity_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::spp::ClockRelativity {
        EphemerisSource::clock_relativity_s(self.source, sat, t_j2000_s)
    }

    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> crate::spp::ClockRelativity {
        EphemerisSource::clock_relativity_for_state_s(self.source, sat, t_j2000_s, position_m)
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        position_m: [f64; 3],
    ) -> crate::spp::ClockRelativity {
        EphemerisSource::clock_relativity_for_state_at_epoch_query(
            self.source,
            sat,
            epoch,
            position_m,
        )
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<crate::spp::PositionClock>>, crate::Error>
    {
        self.source.try_position_clock_at_j2000_s(sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        self.source
            .try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        self.source
            .try_position_clock_group_delay_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionOptionalClock>>,
        crate::Error,
    > {
        self.source.try_position_optional_clock_selected_at_j2000_s(
            sat,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        self.source
            .try_position_clock_group_delay_selected_at_exact_epoch(sat, epoch, selection_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        self.source
            .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch)
    }

    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        self.source
            .try_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        self.source
            .try_transmit_epoch_clock_at_exact_epoch(sat, epoch, selection_j2000_s)
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        self.source
            .try_transmit_epoch_clock_at_epoch_query(sat, epoch, selection_epoch)
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        self.source
            .ephemeris_variance_m2(sat, t_j2000_s, selection_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> f64 {
        self.source
            .ephemeris_variance_at_epoch_query(sat, state_epoch, selection_epoch)
    }
}

impl<E: ObservableEphemerisSource + ?Sized> ObservableEphemerisSource
    for DeclaredScenarioSource<'_, E>
{
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        ObservableEphemerisSource::observable_time_scale(self.source)
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        ObservableEphemerisSource::extrapolates_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn allows_extrapolation(&self) -> bool {
        ObservableEphemerisSource::allows_extrapolation(self.source)
    }

    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        self.source.observable_state_at_j2000_s(sat, t_j2000_s)
    }

    fn clock_includes_relativity(&self) -> bool {
        self.source.clock_includes_relativity()
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        ObservableEphemerisSource::single_frequency_group_delay_s(self.source, sat, t_j2000_s)
    }

    fn observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<(ObservableState, Option<f64>), ObservablesError> {
        ObservableEphemerisSource::observable_state_group_delay_at_j2000_s(
            self.source,
            sat,
            t_j2000_s,
        )
    }

    fn clock_relativity_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::spp::ClockRelativity {
        ObservableEphemerisSource::clock_relativity_s(self.source, sat, t_j2000_s)
    }

    fn try_observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<ObservableState>, ObservablesError> {
        self.source.try_observable_state_at_j2000_s(sat, t_j2000_s)
    }

    fn try_observable_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<Option<f64>>, ObservablesError> {
        self.source
            .try_observable_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn try_observable_state_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<(ObservableState, Option<f64>)>, ObservablesError>
    {
        self.source
            .try_observable_state_group_delay_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn velocity_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        self.source
            .velocity_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
    ) -> Result<[f64; 3], ObservablesError> {
        self.source
            .velocity_selected_at_epoch_query(sat, epoch, selection_j2000_s)
            .and_then(crate::observables::validated_velocity)
    }

    fn velocity_selected_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Result<[f64; 3], ObservablesError> {
        self.source
            .velocity_selected_for_code_at_epoch_query(sat, epoch, selection_j2000_s, code)
            .and_then(crate::observables::validated_velocity)
    }

    // The declared identity does not change what the source computes, so every
    // method it may override is forwarded: its SSR corrections (which SSR bias
    // application reads), its own velocity, and its batch evaluation.
    fn ssr_corrections(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        self.source.ssr_corrections()
    }

    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        self.source.velocity_at_j2000_s(sat, t_j2000_s)
    }

    fn observable_states_at_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epochs_j2000_s: &[f64],
    ) -> Result<crate::observables::ObservableStateBatch, ObservablesError> {
        self.source
            .observable_states_at_j2000_s(satellites, epochs_j2000_s)
    }

    fn observable_states_at_shared_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epoch_j2000_s: f64,
    ) -> crate::observables::ObservableStateBatch {
        self.source
            .observable_states_at_shared_j2000_s(satellites, epoch_j2000_s)
    }

    fn try_observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<(ObservableState, Option<f64>)>, ObservablesError>
    {
        self.source
            .try_observable_state_group_delay_at_j2000_s(sat, t_j2000_s)
    }
}

#[derive(Debug)]
pub(crate) struct SourceTranscript<'a, E> {
    source: &'a E,
    hash: Cell<u64>,
}

impl<'a, E> SourceTranscript<'a, E> {
    pub(crate) fn new(source: &'a E) -> Self {
        Self {
            source,
            hash: Cell::new(0xcbf2_9ce4_8422_2325),
        }
    }

    fn digest(&self) -> String {
        fingerprint_label(self.hash.get())
    }

    fn hash_query(&self, tag: u64, sat: GnssSatelliteId, t_j2000_s: f64) -> u64 {
        let mut hash = self.hash.get();
        hash_u64(&mut hash, tag);
        hash_u64(&mut hash, satellite_hash(sat));
        hash_f64(&mut hash, t_j2000_s);
        hash
    }

    fn store_hash(&self, hash: u64) {
        self.hash.set(hash);
    }

    /// Fold one single-frequency group-delay query and its answer into the digest.
    fn transcribe_group_delay(&self, sat: GnssSatelliteId, t_j2000_s: f64, result: Option<f64>) {
        self.transcribe_optional(0x4752_4f55_5044_4c59, sat, t_j2000_s, result);
    }

    /// Fold one query at `t_j2000_s` with the record selected at `selection_j2000_s`,
    /// under `tag`, and its answer (position, clock and group delay, or none) into the
    /// digest.
    fn transcribe_selected(
        &self,
        tag: u64,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
        answer: Option<(&[f64], Option<f64>)>,
    ) {
        let mut hash = self.hash_query(tag, sat, t_j2000_s);
        hash_u64(&mut hash, 0);
        hash_f64(&mut hash, selection_j2000_s);
        match answer {
            Some((values, optional)) => {
                hash_u64(&mut hash, 1);
                for value in values {
                    hash_f64(&mut hash, *value);
                }
                match optional {
                    Some(value) => {
                        hash_u64(&mut hash, 1);
                        hash_f64(&mut hash, value);
                    }
                    None => hash_u64(&mut hash, 0),
                }
            }
            None => hash_u64(&mut hash, 0),
        }
        self.store_hash(hash);
    }

    fn transcribe_selected_queries(
        &self,
        tag: u64,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        answer: Option<(&[f64], Option<f64>)>,
    ) {
        let mut hash = self.hash_query(tag, sat, state_epoch.j2000_seconds());
        hash_u64(&mut hash, 1);
        for word in state_epoch.exact_hash_words() {
            hash_u64(&mut hash, word);
        }
        hash_u64(&mut hash, 1);
        for word in selection_epoch.exact_hash_words() {
            hash_u64(&mut hash, word);
        }
        match answer {
            Some((values, optional)) => {
                hash_u64(&mut hash, 1);
                for value in values {
                    hash_f64(&mut hash, *value);
                }
                match optional {
                    Some(value) => {
                        hash_u64(&mut hash, 1);
                        hash_f64(&mut hash, value);
                    }
                    None => hash_u64(&mut hash, 0),
                }
            }
            None => hash_u64(&mut hash, 0),
        }
        self.store_hash(hash);
    }

    fn transcribe_selected_exact_scalar(
        &self,
        tag: u64,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
        answer: Option<(&[f64], Option<f64>)>,
    ) {
        if let Some(selection_epoch) =
            crate::astro::time::ExactEpoch::from_binary_j2000_seconds(selection_j2000_s)
        {
            self.transcribe_selected_queries(tag, sat, state_epoch, &selection_epoch, answer);
            return;
        }
        let mut hash = self.hash_query(tag, sat, state_epoch.j2000_seconds());
        hash_u64(&mut hash, 1);
        for word in state_epoch.exact_hash_words() {
            hash_u64(&mut hash, word);
        }
        hash_u64(&mut hash, 0);
        hash_f64(&mut hash, selection_j2000_s);
        match answer {
            Some((values, optional)) => {
                hash_u64(&mut hash, 1);
                for value in values {
                    hash_f64(&mut hash, *value);
                }
                match optional {
                    Some(value) => {
                        hash_u64(&mut hash, 1);
                        hash_f64(&mut hash, value);
                    }
                    None => hash_u64(&mut hash, 0),
                }
            }
            None => hash_u64(&mut hash, 0),
        }
        self.store_hash(hash);
    }

    /// Fold one optional-value query, under `tag`, and its answer into the digest.
    fn transcribe_optional(
        &self,
        tag: u64,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        result: Option<f64>,
    ) {
        let mut hash = self.hash_query(tag, sat, t_j2000_s);
        match result {
            Some(group_delay_s) => {
                hash_u64(&mut hash, 1);
                hash_f64(&mut hash, group_delay_s);
            }
            None => hash_u64(&mut hash, 0),
        }
        self.store_hash(hash);
    }

    fn transcribe_relativity(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        result: crate::spp::ClockRelativity,
    ) {
        let mut hash = self.hash_query(0x5245_4c41_5449_5654, sat, t_j2000_s);
        hash_clock_relativity(&mut hash, result);
        self.store_hash(hash);
    }

    fn transcribe_state_relativity(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
        result: crate::spp::ClockRelativity,
    ) {
        let mut hash = self.hash_query(0x5245_4c41_5449_5653, sat, t_j2000_s);
        for component in position_m {
            hash_f64(&mut hash, component);
        }
        hash_clock_relativity(&mut hash, result);
        self.store_hash(hash);
    }

    fn transcribe_state_relativity_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        position_m: [f64; 3],
        result: crate::spp::ClockRelativity,
    ) {
        let mut hash = self.hash_query(0x5245_4c41_5449_5653, sat, epoch.j2000_seconds());
        for word in epoch.exact_hash_words() {
            hash_u64(&mut hash, word);
        }
        for component in position_m {
            hash_f64(&mut hash, component);
        }
        hash_clock_relativity(&mut hash, result);
        self.store_hash(hash);
    }

    fn record_beidou_spp_delay(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        delay: Option<f64>,
    ) -> Option<f64> {
        let mut hash = self.hash_query(0x4244_535f_5447_4420, sat, selection_epoch.j2000_seconds());
        hash_u64(
            &mut hash,
            u64::from(code == crate::spp::PseudorangeCode::IonosphereFree),
        );
        hash_u64(&mut hash, u64::from(delay.is_some()));
        if let Some(delay_s) = delay {
            hash_f64(&mut hash, delay_s);
        }
        self.store_hash(hash);
        delay
    }
}

impl<E: EphemerisSource> EphemerisSource for SourceTranscript<'_, E> {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        EphemerisSource::extrapolates_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        let delay =
            self.source
                .beidou_spp_group_delay_s(sat, selection_epoch, code, nominal_delay_s);
        self.record_beidou_spp_delay(sat, selection_epoch, code, delay)
    }

    fn beidou_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&crate::astro::time::ExactEpochQuery>,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        let delay = self.source.beidou_spp_group_delay_for_state_s(
            sat,
            state_j2000_s,
            state_epoch,
            selection_epoch,
            code,
            nominal_delay_s,
        );
        self.record_beidou_spp_delay(sat, selection_epoch, code, delay)
    }

    fn try_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&crate::astro::time::ExactEpochQuery>,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Result<Option<f64>, crate::Error> {
        let delay = self.source.try_spp_group_delay_for_state_s(
            sat,
            state_j2000_s,
            state_epoch,
            selection_epoch,
            code,
            nominal_delay_s,
        )?;
        if sat.system == GnssSystem::BeiDou {
            Ok(self.record_beidou_spp_delay(sat, selection_epoch, code, delay))
        } else {
            Ok(delay)
        }
    }

    fn try_transmit_epoch_clock_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        let result = self
            .source
            .try_transmit_epoch_clock_for_code_at_epoch_query(sat, epoch, selection_epoch, code);
        let value = result
            .as_ref()
            .ok()
            .and_then(|clock| clock.map(|v| v.value));
        self.transcribe_selected_queries(
            TRANSMIT_EPOCH_CLOCK_TAG,
            sat,
            epoch,
            selection_epoch,
            value
                .as_ref()
                .map(|clock| (std::slice::from_ref(clock), None)),
        );
        result
    }

    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        let result = self
            .source
            .try_position_clock_code_delay_selected_at_epoch_query(
                sat,
                epoch,
                selection_epoch,
                code,
            );
        match &result {
            Ok(Some(state)) => {
                let (position, clock, group_delay) = state.value;
                let values = [position[0], position[1], position[2], clock];
                self.transcribe_selected_queries(
                    SELECTED_STATE_TAG,
                    sat,
                    epoch,
                    selection_epoch,
                    Some((&values, group_delay)),
                );
                if sat.system == GnssSystem::BeiDou {
                    let _ = self.record_beidou_spp_delay(sat, selection_epoch, code, group_delay);
                }
            }
            Ok(None) | Err(_) => self.transcribe_selected_queries(
                SELECTED_STATE_TAG,
                sat,
                epoch,
                selection_epoch,
                None,
            ),
        }
        result
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        let result = self
            .source
            .try_position_clock_code_delay_at_j2000_s(sat, t_j2000_s, code);
        match &result {
            Ok(Some(state)) => {
                let (position, clock, group_delay) = state.value;
                let values = [position[0], position[1], position[2], clock];
                self.transcribe_selected(
                    SELECTED_STATE_TAG,
                    sat,
                    t_j2000_s,
                    t_j2000_s,
                    Some((&values, group_delay)),
                );
                if sat.system == GnssSystem::BeiDou {
                    if let Some(epoch) =
                        crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t_j2000_s)
                    {
                        let _ = self.record_beidou_spp_delay(sat, &epoch, code, group_delay);
                    }
                }
            }
            Ok(None) | Err(_) => {
                self.transcribe_selected(SELECTED_STATE_TAG, sat, t_j2000_s, t_j2000_s, None)
            }
        }
        result
    }

    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> f64 {
        let variance_m2 = self.source.ephemeris_variance_for_code_at_epoch_query(
            sat,
            state_epoch,
            selection_epoch,
            code,
        );
        self.transcribe_selected_queries(
            EPHEMERIS_VARIANCE_TAG,
            sat,
            state_epoch,
            selection_epoch,
            Some((std::slice::from_ref(&variance_m2), None)),
        );
        variance_m2
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        let carrier = self.source.beidou_spp_carrier_hz();
        let mut hash = self.hash.get();
        hash_u64(&mut hash, 0x4244_535f_4652_4551);
        hash_f64(&mut hash, carrier);
        self.store_hash(hash);
        carrier
    }

    /// Only coefficients the source has enter the digest, so a source without any keeps
    /// its digest.
    fn beidou_klobuchar_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> Option<crate::spp::KlobucharCoeffs> {
        let coefficients = self.source.beidou_klobuchar_at_gpst_j2000_s(t_gpst_j2000_s);
        if let Some(set) = coefficients {
            let mut hash = self.hash.get();
            hash_u64(&mut hash, 0x4244_535f_4b4c_4f42);
            hash_f64(&mut hash, t_gpst_j2000_s);
            for value in set.alpha.into_iter().chain(set.beta) {
                hash_f64(&mut hash, value);
            }
            self.store_hash(hash);
        }
        coefficients
    }

    /// Only sets the source has enter the digest, as for
    /// [`beidou_klobuchar_at_gpst_j2000_s`](EphemerisSource::beidou_klobuchar_at_gpst_j2000_s).
    fn broadcast_ionosphere_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> crate::spp::BroadcastIonosphere {
        let sets = self
            .source
            .broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s);
        let crate::spp::BroadcastIonosphere {
            gps,
            beidou,
            galileo,
            qzss_wide_area,
            qzss_japan_area,
            navic,
            navic_l1,
        } = sets;
        let mut hash = self.hash.get();
        let mut add = |tag: u64, values: &[f64]| {
            hash_u64(&mut hash, tag);
            hash_f64(&mut hash, t_gpst_j2000_s);
            for &value in values {
                hash_f64(&mut hash, value);
            }
        };
        for (tag, set) in [
            (0x4750_535f_4b4c_4f42, gps),
            (0x4244_535f_4b4c_4f42, beidou),
            (0x515a_5357_4b4c_4f42, qzss_wide_area),
            (0x515a_534a_4b4c_4f42, qzss_japan_area),
            (0x4e41_5649_4b4c_4f42, navic),
        ] {
            if let Some(set) = set {
                add(tag, &set.alpha);
                add(tag, &set.beta);
            }
        }
        if let Some(set) = navic_l1 {
            const TAG: u64 = 0x4e41_4c31_4b4c_4f42;
            add(TAG, &set.coefficients.alpha);
            add(TAG, &set.coefficients.beta);
            add(TAG, &set.area.longitude_deg);
            add(TAG, &set.area.latitude_deg);
        }
        if let Some(coeffs) = galileo {
            add(0x4741_4c5f_4e45_5147, &[coeffs.ai0, coeffs.ai1, coeffs.ai2]);
        }
        self.store_hash(hash);
        sets
    }

    /// Only a grid the source has enters the digest, so a source without one keeps its
    /// digest.
    fn sbas_iono_grid_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> Option<crate::sbas::SbasIonoGrid> {
        let grid = self.source.sbas_iono_grid_at_gpst_j2000_s(t_gpst_j2000_s);
        if let Some(grid) = &grid {
            let mut hash = self.hash.get();
            hash_u64(&mut hash, 0x5342_4153_4752_4944);
            hash_f64(&mut hash, t_gpst_j2000_s);
            hash_u64(&mut hash, u64::from(grid.iodi));
            for point in grid.igps() {
                for value in [
                    point.lat_deg,
                    point.lon_deg,
                    point.vertical_delay_m,
                    point.t0_j2000_s,
                ] {
                    hash_f64(&mut hash, value);
                }
                hash_u64(&mut hash, u64::from(point.give_variance_m2.is_some()));
                hash_f64(&mut hash, point.give_variance_m2.unwrap_or(0.0));
            }
            self.store_hash(hash);
        }
        grid
    }

    /// Only a choice other than the default enters the digest, so a source without one
    /// keeps its digest.
    fn nequick_g_arithmetic(&self) -> crate::ionex::NequickGArithmetic {
        let arithmetic = self.source.nequick_g_arithmetic();
        match arithmetic {
            crate::ionex::NequickGArithmetic::Exact => {}
            crate::ionex::NequickGArithmetic::Fast => {
                let mut hash = self.hash.get();
                hash_u64(&mut hash, 0x4e45_5155_4943_4b47);
                self.store_hash(hash);
            }
        }
        arithmetic
    }

    fn supports_rtklib_precise_state(&self) -> bool {
        self.source.supports_rtklib_precise_state()
    }

    fn rtklib_precise_state(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::RtklibEpoch,
    ) -> Result<Option<crate::spp::RtklibPreciseState>, crate::spp::SppError> {
        let result = self.source.rtklib_precise_state(sat, epoch)?;
        let (whole, fraction) = epoch.parts();
        let mut hash = self.hash_query(0x5045_5048_3250_4f53, sat, fraction);
        hash_u64(&mut hash, whole as u64);
        hash_u64(&mut hash, u64::from(result.is_some()));
        if let Some(state) = result {
            for coordinate in state.position_m {
                hash_f64(&mut hash, coordinate);
            }
            hash_f64(&mut hash, state.clock_s);
            hash_f64(&mut hash, state.variance_m2);
        }
        self.store_hash(hash);
        Ok(result)
    }

    fn supports_rtklib_precise_spp(&self) -> bool {
        self.source.supports_rtklib_precise_spp()
    }

    fn try_rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: crate::astro::time::RtklibEpoch,
        pseudorange_m: f64,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.try_rtklib_placed_satellite_for_code(
            sat,
            receive_epoch,
            pseudorange_m,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    fn try_rtklib_placed_satellite_for_code(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: crate::astro::time::RtklibEpoch,
        pseudorange_m: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, crate::spp::SppError> {
        let result = self.source.try_rtklib_placed_satellite_for_code(
            sat,
            receive_epoch,
            pseudorange_m,
            code,
        )?;
        let (whole, fraction) = receive_epoch.parts();
        let mut hash = self.hash_query(0x5341_5450_4f53_5350, sat, fraction);
        hash_u64(&mut hash, whole as u64);
        hash_f64(&mut hash, pseudorange_m);
        hash_u64(&mut hash, u64::from(result.is_some()));
        if let Some(state) = result {
            for coordinate in state.position_m {
                hash_f64(&mut hash, coordinate);
            }
            hash_f64(&mut hash, state.clock_s);
            hash_f64(&mut hash, state.variance_m2);
            hash_f64(&mut hash, state.code_delay_m);
            if sat.system == GnssSystem::BeiDou {
                hash_f64(&mut hash, state.beidou_if_code_delay_m);
            }
            hash_f64(&mut hash, state.carrier_hz);
            hash_u64(&mut hash, u64::from(state.used_fallback_clock));
            hash_u64(&mut hash, u64::from(state.unhealthy));
        }
        self.store_hash(hash);
        Ok(result)
    }

    fn ssr_correction_source(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        self.source.ssr_correction_source()
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        self.source.query_time_scale()
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let result = self.source.position_clock_at_j2000_s(sat, t_j2000_s);
        let mut hash = self.hash_query(0x4550_4845_4d45_5249, sat, t_j2000_s);
        match result {
            Some((position, clock)) => {
                hash_u64(&mut hash, 1);
                for value in position {
                    hash_f64(&mut hash, value);
                }
                hash_f64(&mut hash, clock);
            }
            None => hash_u64(&mut hash, 0),
        }
        self.store_hash(hash);
        result
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        let Some(selection_epoch) =
            crate::astro::time::ExactEpoch::from_binary_j2000_seconds(selection_j2000_s)
        else {
            let result = self
                .source
                .try_position_clock_group_delay_selected_at_exact_epoch(
                    sat,
                    epoch,
                    selection_j2000_s,
                );
            let answer = match &result {
                Ok(Some(state)) => {
                    let (position, clock, group_delay) = state.value;
                    Some(([position[0], position[1], position[2], clock], group_delay))
                }
                Ok(None) | Err(_) => None,
            };
            self.transcribe_selected_exact_scalar(
                SELECTED_STATE_TAG,
                sat,
                &epoch.query(),
                selection_j2000_s,
                answer
                    .as_ref()
                    .map(|(values, optional)| (values.as_slice(), *optional)),
            );
            return result;
        };
        self.try_position_clock_group_delay_selected_at_epoch_query(
            sat,
            &epoch.query(),
            &selection_epoch,
        )
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        let result = self
            .source
            .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch);
        match &result {
            Ok(Some(state)) => {
                let (position, clock, group_delay) = state.value;
                let values = [position[0], position[1], position[2], clock];
                self.transcribe_selected_queries(
                    SELECTED_STATE_TAG,
                    sat,
                    epoch,
                    selection_epoch,
                    Some((&values, group_delay)),
                );
            }
            Ok(None) | Err(_) => self.transcribe_selected_queries(
                SELECTED_STATE_TAG,
                sat,
                epoch,
                selection_epoch,
                None,
            ),
        }
        result
    }

    /// Transcribed with its own tag, so the group delay a single-frequency model
    /// applies is part of the digest.
    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        let result = EphemerisSource::single_frequency_group_delay_s(self.source, sat, t_j2000_s);
        self.transcribe_group_delay(sat, t_j2000_s, result);
        result
    }

    /// Transcribed with its own tag.
    fn clock_relativity_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::spp::ClockRelativity {
        let result = EphemerisSource::clock_relativity_s(self.source, sat, t_j2000_s);
        self.transcribe_relativity(sat, t_j2000_s, result);
        result
    }

    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> crate::spp::ClockRelativity {
        let result =
            EphemerisSource::clock_relativity_for_state_s(self.source, sat, t_j2000_s, position_m);
        self.transcribe_state_relativity(sat, t_j2000_s, position_m, result);
        result
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        position_m: [f64; 3],
    ) -> crate::spp::ClockRelativity {
        let result = EphemerisSource::clock_relativity_for_state_at_epoch_query(
            self.source,
            sat,
            epoch,
            position_m,
        );
        self.transcribe_state_relativity_at_epoch_query(sat, epoch, position_m, result);
        result
    }

    /// The wrapped source's fallible read, hashed as
    /// [`Self::position_clock_at_j2000_s`] hashes it, with a refusal hashed
    /// as an unavailable state.
    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<crate::spp::PositionClock>>, crate::Error>
    {
        let result = self.source.try_position_clock_at_j2000_s(sat, t_j2000_s);
        let mut hash = self.hash_query(0x4550_4845_4d45_5249, sat, t_j2000_s);
        match &result {
            Ok(Some(state)) => {
                let (position, clock) = state.value;
                hash_u64(&mut hash, 1);
                for value in position {
                    hash_f64(&mut hash, value);
                }
                hash_f64(&mut hash, clock);
            }
            Ok(None) | Err(_) => hash_u64(&mut hash, 0),
        }
        self.store_hash(hash);
        result
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
            .map(|state| state.value)
    }

    /// The wrapped source's combined state and group-delay read, transcribed with
    /// the position/clock tag and the group-delay tag so the digest matches
    /// [`EphemerisSource::position_clock_group_delay_at_j2000_s`] while keeping
    /// a single selection and propagating group-delay refusals.
    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        let result = self
            .source
            .try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s);
        let mut hash = self.hash_query(0x4550_4845_4d45_5249, sat, t_j2000_s);
        match &result {
            Ok(Some(state)) => {
                let (position, clock, group_delay) = state.value;
                hash_u64(&mut hash, 1);
                for value in position {
                    hash_f64(&mut hash, value);
                }
                hash_f64(&mut hash, clock);
                self.store_hash(hash);
                self.transcribe_group_delay(sat, t_j2000_s, group_delay);
            }
            Ok(None) | Err(_) => {
                hash_u64(&mut hash, 0);
                self.store_hash(hash);
            }
        }
        result
    }

    /// Transcribed with its own tag and the selection epoch, a refusal as no state.
    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        let result = self
            .source
            .try_position_clock_group_delay_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s);
        match &result {
            Ok(Some(state)) => {
                let (position, clock, group_delay) = state.value;
                let values = [position[0], position[1], position[2], clock];
                self.transcribe_selected(
                    SELECTED_STATE_TAG,
                    sat,
                    t_j2000_s,
                    selection_j2000_s,
                    Some((&values, group_delay)),
                );
            }
            Ok(None) | Err(_) => self.transcribe_selected(
                SELECTED_STATE_TAG,
                sat,
                t_j2000_s,
                selection_j2000_s,
                None,
            ),
        }
        result
    }

    /// Transcribed with its own tag and the selection epoch, a refusal as no clock.
    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        let result = self
            .source
            .try_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s);
        let value = match &result {
            Ok(Some(clock)) => Some(clock.value),
            Ok(None) | Err(_) => None,
        };
        self.transcribe_selected(
            TRANSMIT_EPOCH_CLOCK_TAG,
            sat,
            t_j2000_s,
            selection_j2000_s,
            value
                .as_ref()
                .map(|clock| (std::slice::from_ref(clock), None)),
        );
        result
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        let result =
            self.source
                .try_transmit_epoch_clock_at_epoch_query(sat, epoch, selection_epoch);
        let value = match &result {
            Ok(Some(clock)) => Some(clock.value),
            Ok(None) | Err(_) => None,
        };
        self.transcribe_selected_queries(
            TRANSMIT_EPOCH_CLOCK_TAG,
            sat,
            epoch,
            selection_epoch,
            value
                .as_ref()
                .map(|clock| (std::slice::from_ref(clock), None)),
        );
        result
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        let result =
            self.source
                .try_transmit_epoch_clock_at_exact_epoch(sat, epoch, selection_j2000_s);
        let value = match &result {
            Ok(Some(clock)) => Some(clock.value),
            Ok(None) | Err(_) => None,
        };
        self.transcribe_selected_exact_scalar(
            TRANSMIT_EPOCH_CLOCK_TAG,
            sat,
            &epoch.query(),
            selection_j2000_s,
            value
                .as_ref()
                .map(|clock| (std::slice::from_ref(clock), None)),
        );
        result
    }

    /// Transcribed with its own tag and the selection epoch.
    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        let variance_m2 = self
            .source
            .ephemeris_variance_m2(sat, t_j2000_s, selection_j2000_s);
        self.transcribe_selected(
            EPHEMERIS_VARIANCE_TAG,
            sat,
            t_j2000_s,
            selection_j2000_s,
            Some((std::slice::from_ref(&variance_m2), None)),
        );
        variance_m2
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> f64 {
        let variance_m2 =
            self.source
                .ephemeris_variance_at_epoch_query(sat, state_epoch, selection_epoch);
        self.transcribe_selected_queries(
            EPHEMERIS_VARIANCE_TAG,
            sat,
            state_epoch,
            selection_epoch,
            Some((std::slice::from_ref(&variance_m2), None)),
        );
        variance_m2
    }
}

/// Transcript tag of a transmit-epoch clock query.
const TRANSMIT_EPOCH_CLOCK_TAG: u64 = 0x5458_434c_4f43_4b53;
/// Transcript tag of an ephemeris variance query.
const EPHEMERIS_VARIANCE_TAG: u64 = 0x4550_4856_4152_4941;
/// Transcript tag of a state query with the record selected at another epoch.
const SELECTED_STATE_TAG: u64 = 0x5345_4c53_5441_5445;
/// Transcript tag of a velocity query with the record selected at another epoch.
const SELECTED_VELOCITY_TAG: u64 = 0x5345_4c56_454c_4f43;

impl<E: ObservableEphemerisSource> ObservableEphemerisSource for SourceTranscript<'_, E> {
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        self.source.observable_time_scale()
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        ObservableEphemerisSource::extrapolates_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn allows_extrapolation(&self) -> bool {
        ObservableEphemerisSource::allows_extrapolation(self.source)
    }

    fn ssr_corrections(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        self.source.ssr_corrections()
    }

    fn clock_includes_relativity(&self) -> bool {
        self.source.clock_includes_relativity()
    }

    /// Transcribed with its own tag, so the group delay a single-frequency model
    /// applies is part of the digest.
    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        let result =
            ObservableEphemerisSource::single_frequency_group_delay_s(self.source, sat, t_j2000_s);
        self.transcribe_group_delay(sat, t_j2000_s, result);
        result
    }

    /// Transcribed with its own tag.
    fn clock_relativity_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::spp::ClockRelativity {
        let result = ObservableEphemerisSource::clock_relativity_s(self.source, sat, t_j2000_s);
        self.transcribe_relativity(sat, t_j2000_s, result);
        result
    }

    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        let result = self.source.velocity_at_j2000_s(sat, t_j2000_s)?;
        let mut hash = self.hash_query(0x5645_4c4f_4349_5459, sat, t_j2000_s);
        match &result {
            Ok(velocity) => {
                hash_u64(&mut hash, 1);
                for value in velocity {
                    hash_f64(&mut hash, *value);
                }
            }
            Err(error) => {
                hash_u64(&mut hash, 0);
                hash_u64(&mut hash, observables_error_code(error));
            }
        }
        self.store_hash(hash);
        Some(result)
    }

    /// Transcribed with the tag of [`EphemerisSource::try_transmit_epoch_clock_s`] and the
    /// selection epoch, a failure as no clock.
    fn try_observable_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<Option<f64>>, ObservablesError> {
        let result =
            self.source
                .try_observable_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s);
        let value = match &result {
            Ok(clock) => clock.value,
            Err(_) => None,
        };
        self.transcribe_selected(
            TRANSMIT_EPOCH_CLOCK_TAG,
            sat,
            t_j2000_s,
            selection_j2000_s,
            value
                .as_ref()
                .map(|clock| (std::slice::from_ref(clock), None)),
        );
        result
    }

    /// Transcribed with the tag of
    /// [`EphemerisSource::try_position_clock_group_delay_selected_at_j2000_s`] and the
    /// selection epoch, a failure as no state and an absent clock as NaN.
    fn try_observable_state_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<(ObservableState, Option<f64>)>, ObservablesError>
    {
        let result = self
            .source
            .try_observable_state_group_delay_selected_at_j2000_s(
                sat,
                t_j2000_s,
                selection_j2000_s,
            );
        match &result {
            Ok(state) => {
                let (observable, group_delay) = state.value;
                let values = [
                    observable.position_ecef_m[0],
                    observable.position_ecef_m[1],
                    observable.position_ecef_m[2],
                    observable.clock_s.unwrap_or(f64::NAN),
                ];
                self.transcribe_selected(
                    SELECTED_STATE_TAG,
                    sat,
                    t_j2000_s,
                    selection_j2000_s,
                    Some((&values, group_delay)),
                );
            }
            Err(_) => self.transcribe_selected(
                SELECTED_STATE_TAG,
                sat,
                t_j2000_s,
                selection_j2000_s,
                None,
            ),
        }
        result
    }

    /// Transcribed with its own tag and the selection epoch, a failure as no velocity.
    fn velocity_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        let result = self
            .source
            .velocity_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)?;
        let answer = result.as_ref().ok();
        self.transcribe_selected(
            SELECTED_VELOCITY_TAG,
            sat,
            t_j2000_s,
            selection_j2000_s,
            answer.map(|velocity| (velocity.as_slice(), None)),
        );
        Some(result)
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
    ) -> Result<[f64; 3], ObservablesError> {
        let result = self
            .source
            .velocity_selected_at_epoch_query(sat, epoch, selection_j2000_s)
            .and_then(crate::observables::validated_velocity);
        self.transcribe_selected_exact_scalar(
            SELECTED_VELOCITY_TAG,
            sat,
            epoch,
            selection_j2000_s,
            result.as_ref().ok().map(|v| (v.as_slice(), None)),
        );
        result
    }

    fn velocity_selected_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Result<[f64; 3], ObservablesError> {
        let result = self
            .source
            .velocity_selected_for_code_at_epoch_query(sat, epoch, selection_j2000_s, code)
            .and_then(crate::observables::validated_velocity);
        self.transcribe_selected_exact_scalar(
            SELECTED_VELOCITY_TAG,
            sat,
            epoch,
            selection_j2000_s,
            result.as_ref().ok().map(|v| (v.as_slice(), None)),
        );
        result
    }

    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        self.try_observable_state_at_j2000_s(sat, t_j2000_s)
            .map(|state| state.value)
    }

    /// The wrapped source's read with its UT1 departure, hashed as
    /// [`Self::observable_state_at_j2000_s`] hashes it.
    fn try_observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<ObservableState>, ObservablesError> {
        let result = self.source.try_observable_state_at_j2000_s(sat, t_j2000_s);
        let mut hash = self.hash_query(0x4f42_5345_5256_4552, sat, t_j2000_s);
        match &result {
            Ok(crate::astro::time::Validated { value: state, .. }) => {
                hash_u64(&mut hash, 1);
                for value in state.position_ecef_m {
                    hash_f64(&mut hash, value);
                }
                match state.clock_s {
                    Some(clock) => {
                        hash_u64(&mut hash, 1);
                        hash_f64(&mut hash, clock);
                    }
                    None => hash_u64(&mut hash, 0),
                }
            }
            Err(_) => hash_u64(&mut hash, 0),
        }
        self.store_hash(hash);
        result
    }

    fn observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<(ObservableState, Option<f64>), ObservablesError> {
        self.try_observable_state_group_delay_at_j2000_s(sat, t_j2000_s)
            .map(|state| state.value)
    }

    /// The wrapped source's combined state and group-delay read, transcribed with
    /// the observable-state tag and the group-delay tag so the digest matches
    /// [`ObservableEphemerisSource::observable_state_group_delay_at_j2000_s`]
    /// while keeping a single selection and propagating group-delay refusals.
    fn try_observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<(ObservableState, Option<f64>)>, ObservablesError>
    {
        let result = self
            .source
            .try_observable_state_group_delay_at_j2000_s(sat, t_j2000_s);
        let mut hash = self.hash_query(0x4f42_5345_5256_4552, sat, t_j2000_s);
        match &result {
            Ok(crate::astro::time::Validated {
                value: (state, group_delay),
                ..
            }) => {
                hash_u64(&mut hash, 1);
                for value in state.position_ecef_m {
                    hash_f64(&mut hash, value);
                }
                match state.clock_s {
                    Some(clock) => {
                        hash_u64(&mut hash, 1);
                        hash_f64(&mut hash, clock);
                    }
                    None => hash_u64(&mut hash, 0),
                }
                self.store_hash(hash);
                self.transcribe_group_delay(sat, t_j2000_s, *group_delay);
            }
            Err(_) => {
                hash_u64(&mut hash, 0);
                self.store_hash(hash);
            }
        }
        result
    }
}

/// Parsed IONEX product paired with its scenario identity.
#[derive(Debug, Clone, Copy)]
pub struct DeclaredIonexSource<'a> {
    product: &'a Ionex,
    identity: &'a ScenarioExternalProduct,
}

impl<'a> DeclaredIonexSource<'a> {
    /// Pair an in-memory IONEX product with the identity declared by a scenario.
    pub const fn new(product: &'a Ionex, identity: &'a ScenarioExternalProduct) -> Self {
        Self { product, identity }
    }

    /// Declared identity for this product.
    pub const fn identity(&self) -> &'a ScenarioExternalProduct {
        self.identity
    }

    /// Wrapped IONEX product.
    pub const fn product(&self) -> &'a Ionex {
        self.product
    }
}

/// Optional external media products needed by a scenario.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScenarioMediaSources<'a> {
    /// Declared IONEX grid, required when the ionosphere model is `supplied_ionex`.
    pub ionex: Option<DeclaredIonexSource<'a>>,
}

/// Synthetic Keplerian ephemeris source.
#[derive(Debug, Clone, PartialEq)]
pub struct SyntheticKeplerSource {
    satellites: Vec<SyntheticKeplerOrbit>,
}

impl SyntheticKeplerSource {
    /// Build a source from validated orbit records.
    pub fn new(mut satellites: Vec<SyntheticKeplerOrbit>) -> Result<Self, ScenarioError> {
        if satellites.is_empty() {
            return Err(invalid("satellites", "must not be empty"));
        }
        satellites.sort_by_key(|orbit| orbit.satellite_id);
        for satellite in &satellites {
            satellite.validate()?;
        }
        Ok(Self { satellites })
    }

    /// Orbit records in source order.
    pub fn satellites(&self) -> &[SyntheticKeplerOrbit] {
        &self.satellites
    }

    /// Evaluate one satellite state at seconds since J2000.
    pub fn state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<ObservableState> {
        let orbit = self
            .satellites
            .iter()
            .find(|orbit| orbit.satellite_id == sat)?;
        Some(kepler_state(*orbit, t_j2000_s))
    }
}

impl EphemerisSource for SyntheticKeplerSource {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let state = self.state_at_j2000_s(sat, t_j2000_s)?;
        Some((state.position_ecef_m, state.clock_s.unwrap_or(0.0)))
    }
}

impl ObservableEphemerisSource for SyntheticKeplerSource {
    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        self.state_at_j2000_s(sat, t_j2000_s)
            .ok_or(ObservablesError::NoEphemeris)
    }
}

/// Simulate a scenario that carries synthetic Keplerian satellite records.
///
/// More than [`DEFAULT_MAX_SCENARIO_EPOCHS`] epochs are refused with
/// [`ScenarioError::InvalidInput`] naming `epochs.count`.
pub fn simulate_scenario(scenario: &Scenario) -> Result<SyntheticObservationSet, ScenarioError> {
    simulate_scenario_with_media(scenario, &ScenarioMediaSources::default())
}

/// Simulate a synthetic-Keplerian scenario with declared external media products.
///
/// More than [`DEFAULT_MAX_SCENARIO_EPOCHS`] epochs are refused with
/// [`ScenarioError::InvalidInput`] naming `epochs.count`.
pub fn simulate_scenario_with_media(
    scenario: &Scenario,
    media: &ScenarioMediaSources<'_>,
) -> Result<SyntheticObservationSet, ScenarioError> {
    simulate_scenario_with_media_and_limit(scenario, media, DEFAULT_MAX_SCENARIO_EPOCHS)
}

/// [`simulate_scenario_with_media`] of at most `max_epochs` epochs.
///
/// A scenario with more is refused with [`ScenarioError::InvalidInput`] naming
/// `epochs.count`.
pub fn simulate_scenario_with_media_and_limit(
    scenario: &Scenario,
    media: &ScenarioMediaSources<'_>,
    max_epochs: u64,
) -> Result<SyntheticObservationSet, ScenarioError> {
    scenario.validate()?;
    let ScenarioConstellation::SyntheticKeplerian { satellites } = &scenario.constellation else {
        return Err(ScenarioError::ExternalSourceRequired);
    };
    let source = SyntheticKeplerSource::new(satellites.clone())?;
    simulate_resolved_scenario(scenario, &source, media, max_epochs)
}

/// Simulate an external-product scenario against a declared loaded ephemeris source.
pub fn simulate_scenario_with_source<E>(
    scenario: &Scenario,
    source: &DeclaredScenarioSource<'_, E>,
) -> Result<SyntheticObservationSet, ScenarioError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    simulate_scenario_with_source_and_media(scenario, source, &ScenarioMediaSources::default())
}

/// Simulate an external-product scenario with declared ephemeris and media sources.
///
/// More than [`DEFAULT_MAX_SCENARIO_EPOCHS`] epochs are refused with
/// [`ScenarioError::InvalidInput`] naming `epochs.count`.
pub fn simulate_scenario_with_source_and_media<E>(
    scenario: &Scenario,
    source: &DeclaredScenarioSource<'_, E>,
    media: &ScenarioMediaSources<'_>,
) -> Result<SyntheticObservationSet, ScenarioError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    simulate_scenario_with_source_media_and_limit(
        scenario,
        source,
        media,
        DEFAULT_MAX_SCENARIO_EPOCHS,
    )
}

/// [`simulate_scenario_with_source_and_media`] of at most `max_epochs` epochs.
///
/// A scenario with more is refused with [`ScenarioError::InvalidInput`] naming
/// `epochs.count`.
pub fn simulate_scenario_with_source_media_and_limit<E>(
    scenario: &Scenario,
    source: &DeclaredScenarioSource<'_, E>,
    media: &ScenarioMediaSources<'_>,
    max_epochs: u64,
) -> Result<SyntheticObservationSet, ScenarioError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    scenario.validate()?;
    let ScenarioConstellation::ExternalProducts {
        source: expected, ..
    } = &scenario.constellation
    else {
        return Err(invalid(
            "constellation.kind",
            "external source supplied for synthetic constellation",
        ));
    };
    validate_identity("constellation.source", expected, source.identity())?;
    let transcript = SourceTranscript::new(source.source());
    let set = simulate_resolved_scenario(scenario, &transcript, media, max_epochs)?;
    let actual = transcript.digest();
    if actual != expected.content_digest {
        return Err(ScenarioError::ExternalSourceMismatch {
            field: "constellation.source.content_digest",
            expected: expected.content_digest.clone(),
            actual,
        });
    }
    Ok(set)
}

/// Compute the core-verified ephemeris transcript fingerprint for a scenario and source.
///
/// The fingerprint comes from a simulation, which has at most
/// [`DEFAULT_MAX_SCENARIO_EPOCHS`] epochs.
pub fn scenario_source_transcript_fingerprint<E>(
    scenario: &Scenario,
    source: &DeclaredScenarioSource<'_, E>,
    media: &ScenarioMediaSources<'_>,
) -> Result<String, ScenarioError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    scenario_source_transcript_fingerprint_with_limit(
        scenario,
        source,
        media,
        DEFAULT_MAX_SCENARIO_EPOCHS,
    )
}

/// [`scenario_source_transcript_fingerprint`] of at most `max_epochs` epochs.
///
/// A scenario with more is refused with [`ScenarioError::InvalidInput`] naming
/// `epochs.count`.
pub fn scenario_source_transcript_fingerprint_with_limit<E>(
    scenario: &Scenario,
    source: &DeclaredScenarioSource<'_, E>,
    media: &ScenarioMediaSources<'_>,
    max_epochs: u64,
) -> Result<String, ScenarioError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    scenario.validate()?;
    let ScenarioConstellation::ExternalProducts {
        source: expected, ..
    } = &scenario.constellation
    else {
        return Err(invalid(
            "constellation.kind",
            "external source fingerprint requires external products",
        ));
    };
    if expected.kind != source.identity().kind
        || expected.product_id != source.identity().product_id
    {
        return Err(ScenarioError::ExternalSourceMismatch {
            field: "constellation.source",
            expected: expected.label(),
            actual: source.identity().label(),
        });
    }
    let transcript = SourceTranscript::new(source.source());
    let _ = simulate_resolved_scenario(scenario, &transcript, media, max_epochs)?;
    Ok(transcript.digest())
}

/// Compute the core-verified fingerprint for a parsed IONEX product.
///
/// The fingerprint hashes the product's IONEX text, so a product the IONEX
/// writer refuses has none and returns [`ScenarioError::Ionosphere`].
pub fn ionex_content_fingerprint(ionex: &Ionex) -> Result<String, ScenarioError> {
    let text = ionex
        .to_ionex_string()
        .map_err(|error| ScenarioError::Ionosphere(error.to_string()))?;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash_str(&mut hash, &text);
    Ok(fingerprint_label(hash))
}

fn simulate_resolved_scenario<E>(
    scenario: &Scenario,
    source: &E,
    media: &ScenarioMediaSources<'_>,
    max_epochs: u64,
) -> Result<SyntheticObservationSet, ScenarioError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    let epochs = scenario.epochs.try_epochs_j2000_s(max_epochs)?;
    let satellites = scenario.satellites();
    let signal_by_system = signal_map(&scenario.signals);
    let mut receiver_clock = ClockSynth::new(
        scenario.error_budget.receiver_clock,
        mix_seed(scenario.seed, NOISE_STREAM_RECEIVER_CLOCK),
    );
    let mut satellite_clocks: BTreeMap<GnssSatelliteId, ClockSynth> = satellites
        .iter()
        .copied()
        .map(|sat| {
            (
                sat,
                ClockSynth::new(
                    scenario.error_budget.satellite_clock,
                    mix_seed(scenario.seed ^ satellite_hash(sat), NOISE_STREAM_SAT_CLOCK),
                ),
            )
        })
        .collect();
    let mut noise = SplitMix64::new(mix_seed(scenario.seed, NOISE_STREAM_OBSERVABLE));

    let refused = |error: GridError| invalid("epochs.count", error.reason());
    let mut receiver_truth = reserved(epochs.len()).map_err(refused)?;
    let mut observations = SyntheticObservableArrays::new(epochs.len()).map_err(refused)?;
    let mut truth_terms = SyntheticTermArrays::new();

    for (epoch_index, &t_rx_j2000_s) in epochs.iter().enumerate() {
        let receiver = receiver_state(scenario, t_rx_j2000_s, &mut receiver_clock)?;
        receiver_truth.push(receiver);
        observations.epoch_offsets.push(observations.len());
        let epoch_context = EpochContext::new(scenario, t_rx_j2000_s);

        for &sat in &satellites {
            let Some(signals) = signal_by_system.get(&sat.system) else {
                continue;
            };
            let Some(sat_clock) = satellite_clocks.get_mut(&sat) else {
                continue;
            };
            let sat_clock_error = sat_clock.sample(t_rx_j2000_s - scenario.epochs.start_j2000_s);
            for signal in signals {
                let thermal_code_m =
                    thermal_noise_m(scenario.error_budget.thermal_noise, &mut noise);
                let thermal_phase_m =
                    thermal_phase_noise_m(scenario.error_budget.thermal_noise, &mut noise);
                let thermal_doppler_hz =
                    thermal_doppler_noise_hz(scenario.error_budget.thermal_noise, &mut noise);

                let Some((pseudorange_m, mut terms)) = synthesize_pseudorange(
                    source,
                    PseudorangeRequest {
                        sat,
                        receiver,
                        signal,
                        scenario,
                        epoch_context: &epoch_context,
                        media,
                        sat_clock_error_s: sat_clock_error.offset_s,
                        thermal_noise_m: thermal_code_m,
                    },
                )?
                else {
                    continue;
                };

                let phase_cycles = synthesize_phase_terms(&mut terms, signal, thermal_phase_m);
                let doppler_hz = synthesize_doppler_terms(
                    source,
                    sat,
                    receiver,
                    signal.carrier_hz,
                    sat_clock_error.rate_s_s,
                    thermal_doppler_hz,
                    &mut terms,
                )?;

                observations.reserve_observation().map_err(refused)?;
                truth_terms.reserve_observation().map_err(refused)?;
                observations.epoch_index.push(epoch_index);
                observations.satellite_id.push(sat);
                observations
                    .code_observable
                    .push(signal.code_observable.clone());
                observations
                    .phase_observable
                    .push(signal.phase_observable.clone());
                observations
                    .doppler_observable
                    .push(signal.doppler_observable.clone());
                observations.carrier_hz.push(signal.carrier_hz);
                observations.pseudorange_m.push(pseudorange_m);
                observations.carrier_phase_cycles.push(phase_cycles);
                observations.doppler_hz.push(doppler_hz);
                truth_terms.push(terms);
            }
        }
    }
    observations.epoch_offsets.push(observations.len());

    Ok(SyntheticObservationSet {
        schema_version: scenario.schema_version,
        engine_version: SCENARIO_ENGINE_VERSION.to_string(),
        seed: scenario.seed,
        receiver_truth,
        observations,
        truth_terms,
    })
}

#[derive(Debug, Clone, Copy)]
struct EpochContext {
    t_rx_second_of_day_s: f64,
    day_of_year: f64,
    corrections: Corrections,
    klobuchar: KlobucharCoeffs,
    met: SurfaceMet,
}

impl EpochContext {
    fn new(scenario: &Scenario, t_rx_j2000_s: f64) -> Self {
        let time = obs_epoch_time(t_rx_j2000_s);
        let corrections = Corrections {
            ionosphere: scenario.error_budget.ionosphere.corrections().ionosphere,
            troposphere: scenario.error_budget.troposphere.corrections().troposphere,
        };
        Self {
            t_rx_second_of_day_s: second_of_day(
                i32::from(time.hour),
                i32::from(time.minute),
                time.second,
            ),
            day_of_year: day_of_year(
                time.year,
                i32::from(time.month),
                i32::from(time.day),
                i32::from(time.hour),
                i32::from(time.minute),
                time.second,
            ),
            corrections,
            klobuchar: scenario.error_budget.ionosphere.coefficients(),
            met: scenario.error_budget.troposphere.surface_met(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ObservationTerms {
    geometric_range_m: f64,
    satellite_clock_m: f64,
    receiver_clock_m: f64,
    satellite_clock_error_m: f64,
    ionosphere_m: f64,
    troposphere_m: f64,
    thermal_noise_m: f64,
    multipath_m: f64,
    quantization_m: f64,
    carrier_phase_geometric_cycles: f64,
    carrier_phase_receiver_clock_cycles: f64,
    carrier_phase_satellite_clock_cycles: f64,
    carrier_phase_satellite_clock_error_cycles: f64,
    carrier_phase_ionosphere_cycles: f64,
    carrier_phase_troposphere_cycles: f64,
    carrier_phase_thermal_noise_cycles: f64,
    carrier_phase_bias_cycles: f64,
    carrier_phase_quantization_cycles: f64,
    doppler_satellite_motion_hz: f64,
    doppler_receiver_motion_hz: f64,
    doppler_satellite_clock_hz: f64,
    doppler_receiver_clock_hz: f64,
    doppler_satellite_clock_error_hz: f64,
    doppler_thermal_noise_hz: f64,
    doppler_quantization_hz: f64,
}

#[derive(Debug, Clone, Copy)]
struct PseudorangeRequest<'a, 'm> {
    sat: GnssSatelliteId,
    receiver: SyntheticReceiverTruth,
    signal: &'a ScenarioSignal,
    scenario: &'a Scenario,
    epoch_context: &'a EpochContext,
    media: &'a ScenarioMediaSources<'m>,
    sat_clock_error_s: f64,
    thermal_noise_m: f64,
}

fn synthesize_pseudorange<E>(
    source: &E,
    request: PseudorangeRequest<'_, '_>,
) -> Result<Option<(f64, ObservationTerms)>, ScenarioError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    let PseudorangeRequest {
        sat,
        receiver,
        signal,
        scenario,
        epoch_context,
        media,
        sat_clock_error_s,
        thermal_noise_m,
    } = request;
    let mask_rad = scenario.error_budget.elevation_mask_deg.to_radians();
    let mut p_meas_m = rough_range(source, sat, receiver.position_ecef_m, receiver.t_rx_j2000_s)?;
    let mut out = None;
    for _ in 0..FIXED_POINT_ITERS {
        let model = spp_model(source, sat, receiver, p_meas_m, scenario, epoch_context)?;
        if model.el_rad < mask_rad {
            return Ok(None);
        }
        let ionosphere_m =
            ionosphere_delay_m(source, sat, receiver, signal, scenario, media, model.iono_m)?;
        let multipath_m = multipath_m(
            scenario.error_budget.multipath,
            model.el_rad,
            signal.carrier_hz,
        );
        let satellite_clock_error_m = -C_M_S * sat_clock_error_s;
        let mut unrounded = model.rho_m;
        unrounded += receiver.clock_m;
        unrounded += -C_M_S * model.dt_sat_s;
        unrounded += satellite_clock_error_m;
        unrounded += ionosphere_m;
        unrounded += model.tropo_m;
        unrounded += thermal_noise_m;
        unrounded += multipath_m;
        let terms = ObservationTerms {
            geometric_range_m: model.rho_m,
            satellite_clock_m: -C_M_S * model.dt_sat_s,
            receiver_clock_m: receiver.clock_m,
            satellite_clock_error_m,
            ionosphere_m,
            troposphere_m: model.tropo_m,
            thermal_noise_m,
            multipath_m,
            quantization_m: 0.0,
            carrier_phase_geometric_cycles: 0.0,
            carrier_phase_receiver_clock_cycles: 0.0,
            carrier_phase_satellite_clock_cycles: 0.0,
            carrier_phase_satellite_clock_error_cycles: 0.0,
            carrier_phase_ionosphere_cycles: 0.0,
            carrier_phase_troposphere_cycles: 0.0,
            carrier_phase_thermal_noise_cycles: 0.0,
            carrier_phase_bias_cycles: 0.0,
            carrier_phase_quantization_cycles: 0.0,
            doppler_satellite_motion_hz: 0.0,
            doppler_receiver_motion_hz: 0.0,
            doppler_satellite_clock_hz: 0.0,
            doppler_receiver_clock_hz: 0.0,
            doppler_satellite_clock_error_hz: 0.0,
            doppler_thermal_noise_hz: 0.0,
            doppler_quantization_hz: 0.0,
        };
        p_meas_m = unrounded;
        out = Some((unrounded, terms, model.el_rad));
    }
    Ok(out.map(|(pseudorange_m, terms, _)| (pseudorange_m, terms)))
}

fn spp_model<E>(
    source: &E,
    sat: GnssSatelliteId,
    receiver: SyntheticReceiverTruth,
    p_meas_m: f64,
    scenario: &Scenario,
    epoch_context: &EpochContext,
) -> Result<crate::spp::SatModel, ScenarioError>
where
    E: EphemerisSource,
{
    let glonass_channels = BTreeMap::new();
    let tracked = crate::spp::Ut1TrackedSource::new(source);
    let env = SatModelEnv {
        eph: &tracked,
        t_rx_j2000_s: receiver.t_rx_j2000_s,
        receive_epoch: None,
        t_rx_second_of_day_s: epoch_context.t_rx_second_of_day_s,
        day_of_year: epoch_context.day_of_year,
        corrections: epoch_context.corrections,
        met: crate::spp::ModelMet::Stated(epoch_context.met),
        troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
        glonass_channels: &glonass_channels,
        model: SppModelRecipe::reference(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    let ionosphere = match &scenario.error_budget.ionosphere {
        ScenarioIonosphereModel::Off => SppIonosphere::Klobuchar(KlobucharCoeffs {
            alpha: [0.0; 4],
            beta: [0.0; 4],
        }),
        ScenarioIonosphereModel::Klobuchar { .. } => {
            SppIonosphere::Klobuchar(epoch_context.klobuchar)
        }
        ScenarioIonosphereModel::SuppliedIonex { .. } => {
            SppIonosphere::Klobuchar(KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [0.0; 4],
            })
        }
    };
    let model = sat_model_checked(
        &env,
        sat,
        receiver.position_ecef_m,
        receiver.clock_m,
        p_meas_m,
        ionosphere,
    );
    if let Some(reason) = tracked.refusal() {
        return Err(ScenarioError::Ut1OutsideCoverage {
            satellite: sat,
            reason,
        });
    }
    match model {
        Ok(model) => Ok(model),
        Err(SatModelGap::MissingGroupDelay) => Err(ScenarioError::InvalidInput {
            field: "broadcast group delay for the selected code",
            reason: "missing",
        }),
        Err(_) => Err(ScenarioError::NoEphemeris { satellite: sat }),
    }
}

/// The source's state for `sat`, with a UT1 refusal kept as its own error.
fn scenario_position_clock<E>(
    source: &E,
    sat: GnssSatelliteId,
    t_j2000_s: f64,
) -> Result<([f64; 3], f64), ScenarioError>
where
    E: EphemerisSource,
{
    match source.try_position_clock_at_j2000_s(sat, t_j2000_s) {
        Ok(Some(state)) => Ok(state.value),
        Ok(None) => Err(ScenarioError::NoEphemeris { satellite: sat }),
        Err(crate::Error::Ut1OutsideCoverage(reason)) => Err(ScenarioError::Ut1OutsideCoverage {
            satellite: sat,
            reason,
        }),
        Err(crate::Error::MissingBroadcastGroupDelay(_)) => Err(ScenarioError::InvalidInput {
            field: "broadcast group delay for the selected code",
            reason: "missing",
        }),
        Err(_) => Err(ScenarioError::NoEphemeris { satellite: sat }),
    }
}

fn rough_range<E>(
    source: &E,
    sat: GnssSatelliteId,
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
) -> Result<f64, ScenarioError>
where
    E: EphemerisSource,
{
    let (sat_pos, sat_clock_s) = scenario_position_clock(source, sat, t_rx_j2000_s)?;
    Ok(norm3(sub3(sat_pos, receiver_ecef_m)) - C_M_S * sat_clock_s)
}

fn source_clock_rate_s_s<E>(
    source: &E,
    sat: GnssSatelliteId,
    t_j2000_s: f64,
) -> Result<f64, ScenarioError>
where
    E: EphemerisSource,
{
    let (_, plus) = scenario_position_clock(source, sat, t_j2000_s + 0.5)?;
    let (_, minus) = scenario_position_clock(source, sat, t_j2000_s - 0.5)?;
    Ok((plus - minus) / 1.0)
}

fn ionosphere_delay_m<E>(
    source: &E,
    sat: GnssSatelliteId,
    receiver: SyntheticReceiverTruth,
    signal: &ScenarioSignal,
    scenario: &Scenario,
    media: &ScenarioMediaSources<'_>,
    klobuchar_iono_m: f64,
) -> Result<f64, ScenarioError>
where
    E: ObservableEphemerisSource,
{
    let ScenarioIonosphereModel::SuppliedIonex { source: expected } =
        &scenario.error_budget.ionosphere
    else {
        return Ok(klobuchar_iono_m);
    };
    let Some(ionex) = media.ionex else {
        return Err(ScenarioError::ExternalIonosphereRequired);
    };
    validate_identity("error_budget.ionosphere.source", expected, ionex.identity())?;
    let actual = ionex_content_fingerprint(ionex.product())?;
    if actual != expected.content_digest {
        return Err(ScenarioError::ExternalSourceMismatch {
            field: "error_budget.ionosphere.source.content_digest",
            expected: expected.content_digest.clone(),
            actual,
        });
    }
    let prediction = predict(
        source,
        sat,
        receiver.position_ecef_m,
        receiver.t_rx_j2000_s,
        crate::observables::PredictOptions {
            carrier_hz: signal.carrier_hz,
            extrapolate: true,
            ..crate::observables::PredictOptions::default()
        },
    )
    .map_err(ScenarioError::Observable)?;
    let receiver_geodetic = receiver_geodetic(receiver.position_ecef_m)?;
    validate::finite(receiver.t_rx_j2000_s, "t_rx_j2000_s").map_err(map_field)?;
    let epoch = crate::ionex::gpst_query_instant(receiver.t_rx_j2000_s)
        .ok_or_else(|| invalid("t_rx_j2000_s", "must lie within the i64 seconds"))?;
    ionex_slant_delay(
        ionex.product(),
        receiver_geodetic,
        prediction.elevation_deg.to_radians(),
        prediction.azimuth_deg.to_radians(),
        epoch,
        signal.carrier_hz,
    )
    .map_err(|error| ScenarioError::Ionosphere(error.to_string()))
}

fn synthesize_phase_terms(
    terms: &mut ObservationTerms,
    signal: &ScenarioSignal,
    thermal_phase_m: f64,
) -> f64 {
    let lambda = wavelength_m(signal.carrier_hz);
    let mut phase_cycles = terms.geometric_range_m / lambda;
    terms.carrier_phase_geometric_cycles = phase_cycles;
    let value = terms.receiver_clock_m / lambda;
    terms.carrier_phase_receiver_clock_cycles = value;
    phase_cycles += value;
    let value = terms.satellite_clock_m / lambda;
    terms.carrier_phase_satellite_clock_cycles = value;
    phase_cycles += value;
    let value = terms.satellite_clock_error_m / lambda;
    terms.carrier_phase_satellite_clock_error_cycles = value;
    phase_cycles += value;
    let value = -terms.ionosphere_m / lambda;
    terms.carrier_phase_ionosphere_cycles = value;
    phase_cycles += value;
    let value = terms.troposphere_m / lambda;
    terms.carrier_phase_troposphere_cycles = value;
    phase_cycles += value;
    let value = thermal_phase_m / lambda;
    terms.carrier_phase_thermal_noise_cycles = value;
    phase_cycles += value;
    terms.carrier_phase_bias_cycles = signal.carrier_phase_bias_cycles;
    phase_cycles += signal.carrier_phase_bias_cycles;
    terms.carrier_phase_quantization_cycles = 0.0;
    phase_cycles
}

fn synthesize_doppler_terms<E>(
    source: &E,
    sat: GnssSatelliteId,
    receiver: SyntheticReceiverTruth,
    carrier_hz: f64,
    sat_clock_error_rate_s_s: f64,
    thermal_doppler_hz: f64,
    terms: &mut ObservationTerms,
) -> Result<f64, ScenarioError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    let prediction = predict(
        source,
        sat,
        receiver.position_ecef_m,
        receiver.t_rx_j2000_s,
        crate::observables::PredictOptions {
            carrier_hz,
            extrapolate: true,
            ..crate::observables::PredictOptions::default()
        },
    )
    .map_err(ScenarioError::Observable)?;
    let receiver_range_rate = dot3(prediction.los_unit, receiver.velocity_ecef_m_s);
    let mut doppler_hz = prediction.doppler_hz;
    terms.doppler_satellite_motion_hz = doppler_hz;
    let value = receiver_range_rate * carrier_hz / C_M_S;
    terms.doppler_receiver_motion_hz = value;
    doppler_hz += value;
    let value = source_clock_rate_s_s(source, sat, receiver.t_rx_j2000_s)? * carrier_hz;
    terms.doppler_satellite_clock_hz = value;
    doppler_hz += value;
    let value = -receiver.clock_rate_m_s * carrier_hz / C_M_S;
    terms.doppler_receiver_clock_hz = value;
    doppler_hz += value;
    let value = sat_clock_error_rate_s_s * carrier_hz;
    terms.doppler_satellite_clock_error_hz = value;
    doppler_hz += value;
    terms.doppler_thermal_noise_hz = thermal_doppler_hz;
    doppler_hz += thermal_doppler_hz;
    terms.doppler_quantization_hz = 0.0;
    Ok(doppler_hz)
}

fn receiver_state(
    scenario: &Scenario,
    t_rx_j2000_s: f64,
    clock: &mut ClockSynth,
) -> Result<SyntheticReceiverTruth, ScenarioError> {
    let offset_s = t_rx_j2000_s - scenario.epochs.start_j2000_s;
    let (position_ecef_m, velocity_ecef_m_s) = match &scenario.receiver {
        ScenarioReceiver::StaticGeodetic { position } => {
            let ecef = geodetic_to_itrf(position.to_wgs84()?)
                .map_err(|error| ScenarioError::Frame(error.to_string()))?
                .as_array();
            (ecef, [0.0; 3])
        }
        ScenarioReceiver::KinematicWaypoints { waypoints } => {
            interpolate_receiver_waypoints(waypoints, offset_s)?
        }
    };
    let clock_sample = clock.sample(offset_s);
    Ok(SyntheticReceiverTruth {
        t_rx_j2000_s,
        position_ecef_m,
        velocity_ecef_m_s,
        clock_m: C_M_S * clock_sample.offset_s,
        clock_rate_m_s: C_M_S * clock_sample.rate_s_s,
    })
}

fn interpolate_receiver_waypoints(
    waypoints: &[ScenarioReceiverWaypoint],
    offset_s: f64,
) -> Result<([f64; 3], [f64; 3]), ScenarioError> {
    let mut segment = waypoints
        .windows(2)
        .last()
        .expect("validated waypoint count");
    for pair in waypoints.windows(2) {
        if offset_s >= pair[0].offset_s && offset_s <= pair[1].offset_s {
            segment = pair;
            break;
        }
    }
    let start = segment[0];
    let end = segment[1];
    let p0 = geodetic_to_itrf(start.position.to_wgs84()?)
        .map_err(|error| ScenarioError::Frame(error.to_string()))?
        .as_array();
    let p1 = geodetic_to_itrf(end.position.to_wgs84()?)
        .map_err(|error| ScenarioError::Frame(error.to_string()))?
        .as_array();
    let dt = end.offset_s - start.offset_s;
    let u = ((offset_s - start.offset_s) / dt).clamp(0.0, 1.0);
    let position = [
        p0[0] + (p1[0] - p0[0]) * u,
        p0[1] + (p1[1] - p0[1]) * u,
        p0[2] + (p1[2] - p0[2]) * u,
    ];
    let velocity = start.velocity_ecef_m_s.unwrap_or([
        (p1[0] - p0[0]) / dt,
        (p1[1] - p0[1]) / dt,
        (p1[2] - p0[2]) / dt,
    ]);
    Ok((position, velocity))
}

fn kepler_state(orbit: SyntheticKeplerOrbit, t_j2000_s: f64) -> ObservableState {
    let dt = t_j2000_s - orbit.epoch_j2000_s;
    let n_rad_s = (GM_EARTH_M3_S2
        / (orbit.semi_major_axis_m * orbit.semi_major_axis_m * orbit.semi_major_axis_m))
        .sqrt();
    let mean_anomaly = orbit.mean_anomaly_rad + n_rad_s * dt;
    let eccentric_anomaly = solve_kepler(mean_anomaly, orbit.eccentricity);
    let cos_e = libm::cos(eccentric_anomaly);
    let sin_e = libm::sin(eccentric_anomaly);
    let a = orbit.semi_major_axis_m;
    let e = orbit.eccentricity;
    let one_minus_e2 = 1.0 - e * e;
    let x_orb = a * (cos_e - e);
    let y_orb = a * one_minus_e2.sqrt() * sin_e;
    let eci = perifocal_to_inertial(
        [x_orb, y_orb, 0.0],
        orbit.raan_rad,
        orbit.inclination_rad,
        orbit.arg_perigee_rad,
    );
    let theta = OMEGA_E_DOT_RAD_S * dt;
    let cos_t = libm::cos(theta);
    let sin_t = libm::sin(theta);
    let ecef = [
        cos_t * eci[0] + sin_t * eci[1],
        -sin_t * eci[0] + cos_t * eci[1],
        eci[2],
    ];
    ObservableState {
        position_ecef_m: ecef,
        clock_s: Some(orbit.clock_bias_s + orbit.clock_drift_s_s * dt),
    }
}

fn solve_kepler(mean_anomaly_rad: f64, eccentricity: f64) -> f64 {
    let mut e_anomaly = mean_anomaly_rad;
    for _ in 0..16 {
        let sin_e = libm::sin(e_anomaly);
        let cos_e = libm::cos(e_anomaly);
        let f = e_anomaly - eccentricity * sin_e - mean_anomaly_rad;
        let fp = 1.0 - eccentricity * cos_e;
        e_anomaly -= f / fp;
    }
    e_anomaly
}

fn perifocal_to_inertial(
    position: [f64; 3],
    raan_rad: f64,
    inclination_rad: f64,
    arg_perigee_rad: f64,
) -> [f64; 3] {
    let cos_o = libm::cos(raan_rad);
    let sin_o = libm::sin(raan_rad);
    let cos_i = libm::cos(inclination_rad);
    let sin_i = libm::sin(inclination_rad);
    let cos_w = libm::cos(arg_perigee_rad);
    let sin_w = libm::sin(arg_perigee_rad);
    let r11 = cos_o * cos_w - sin_o * sin_w * cos_i;
    let r12 = -cos_o * sin_w - sin_o * cos_w * cos_i;
    let r21 = sin_o * cos_w + cos_o * sin_w * cos_i;
    let r22 = -sin_o * sin_w + cos_o * cos_w * cos_i;
    let r31 = sin_w * sin_i;
    let r32 = cos_w * sin_i;
    [
        r11 * position[0] + r12 * position[1],
        r21 * position[0] + r22 * position[1],
        r31 * position[0] + r32 * position[1],
    ]
}

#[derive(Debug, Clone, Copy)]
struct ClockSample {
    offset_s: f64,
    rate_s_s: f64,
}

#[derive(Debug, Clone, Copy)]
struct ClockSynth {
    model: ScenarioClockModel,
    rng: SplitMix64,
    last_offset_s: Option<f64>,
    phase_noise_s: f64,
    frequency_noise: f64,
    flicker_frequency: f64,
}

impl ClockSynth {
    fn new(model: ScenarioClockModel, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let flicker = if model.enabled {
            let coeff = coefficient(model, PowerLawNoiseType::FlickerFM);
            coeff.sqrt() * rng.standard_normal()
        } else {
            0.0
        };
        Self {
            model,
            rng,
            last_offset_s: None,
            phase_noise_s: 0.0,
            frequency_noise: 0.0,
            flicker_frequency: flicker,
        }
    }

    fn sample(&mut self, offset_s: f64) -> ClockSample {
        if !self.model.enabled {
            return ClockSample {
                offset_s: 0.0,
                rate_s_s: 0.0,
            };
        }
        let dt_s = self
            .last_offset_s
            .map_or(0.0, |previous| (offset_s - previous).max(0.0));
        self.last_offset_s = Some(offset_s);
        let mut rate_s_s = self.model.drift_s_s + self.flicker_frequency + self.frequency_noise;
        if dt_s > 0.0 {
            let rw_fm = coefficient(self.model, PowerLawNoiseType::RandomWalkFM);
            if rw_fm > 0.0 {
                self.frequency_noise += (rw_fm * dt_s).sqrt() * self.rng.standard_normal();
            }
            rate_s_s = self.model.drift_s_s + self.flicker_frequency + self.frequency_noise;
            let white_fm = coefficient(self.model, PowerLawNoiseType::WhiteFM);
            if white_fm > 0.0 {
                let phase_step_s = (white_fm * dt_s).sqrt() * self.rng.standard_normal();
                self.phase_noise_s += phase_step_s;
                rate_s_s += phase_step_s / dt_s;
            }
            self.phase_noise_s += self.frequency_noise * dt_s;
        }
        let pm_dt = dt_s.max(1.0);
        let flicker_pm = coefficient(self.model, PowerLawNoiseType::FlickerPM);
        let white_pm = coefficient(self.model, PowerLawNoiseType::WhitePM);
        let pm_noise = if flicker_pm == 0.0 && white_pm == 0.0 {
            0.0
        } else {
            (flicker_pm / pm_dt).sqrt() * self.rng.standard_normal()
                + (white_pm / (pm_dt * pm_dt)).sqrt() * self.rng.standard_normal()
        };
        let offset_s = self.model.bias_s
            + self.model.drift_s_s * offset_s
            + self.flicker_frequency * offset_s
            + self.phase_noise_s
            + pm_noise;
        ClockSample { offset_s, rate_s_s }
    }
}

fn coefficient(model: ScenarioClockModel, noise_type: PowerLawNoiseType) -> f64 {
    model.power_law_coefficients[noise_type.coefficient_index()]
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct SplitMix64 {
    state: u64,
    spare_normal: Option<f64>,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit_f64(&mut self) -> f64 {
        let bits = 0x3ff0_0000_0000_0000 | (self.next_u64() >> 12);
        f64::from_bits(bits) - 1.0
    }

    fn standard_normal(&mut self) -> f64 {
        if let Some(value) = self.spare_normal.take() {
            return value;
        }
        loop {
            let u = 2.0 * self.unit_f64() - 1.0;
            let v = 2.0 * self.unit_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * libm::log(s) / s).sqrt();
                self.spare_normal = Some(v * scale);
                return u * scale;
            }
        }
    }
}

fn thermal_noise_m(model: ScenarioThermalNoise, rng: &mut SplitMix64) -> f64 {
    if model.enabled && model.pseudorange_sigma_m > 0.0 {
        model.pseudorange_sigma_m * rng.standard_normal()
    } else {
        0.0
    }
}

fn thermal_phase_noise_m(model: ScenarioThermalNoise, rng: &mut SplitMix64) -> f64 {
    if model.enabled && model.carrier_phase_sigma_m > 0.0 {
        model.carrier_phase_sigma_m * rng.standard_normal()
    } else {
        0.0
    }
}

fn thermal_doppler_noise_hz(model: ScenarioThermalNoise, rng: &mut SplitMix64) -> f64 {
    if model.enabled && model.doppler_sigma_hz > 0.0 {
        model.doppler_sigma_hz * rng.standard_normal()
    } else {
        0.0
    }
}

fn multipath_m(model: ScenarioSpecularMultipath, elevation_rad: f64, carrier_hz: f64) -> f64 {
    if !model.enabled || model.amplitude_m == 0.0 {
        return 0.0;
    }
    let lambda = wavelength_m(carrier_hz);
    let phase = 4.0 * core::f64::consts::PI * model.reflector_height_m * libm::sin(elevation_rad)
        / lambda
        + model.phase_rad;
    model.amplitude_m * libm::cos(phase)
}

fn wavelength_m(carrier_hz: f64) -> f64 {
    C_M_S / carrier_hz
}

fn round_rinex(value: f64) -> f64 {
    (value * RINEX_QUANTIZATION).round() / RINEX_QUANTIZATION
}

/// A coordinate in the digits of the `APPROX POSITION XYZ` record (`F14.4`).
/// The added zero turns a negative zero into zero.
fn round_rinex_position(value_m: f64) -> f64 {
    (value_m * RINEX_POSITION_QUANTIZATION).round() / RINEX_POSITION_QUANTIZATION + 0.0
}

/// The whole second and the count of 0.1 microseconds after it that an epoch
/// record states for a time.
fn rinex_epoch_ticks(t_j2000_s: f64) -> (i64, i64) {
    let whole = t_j2000_s.floor();
    let ticks = ((t_j2000_s - whole) * RINEX_EPOCH_TICKS_PER_S as f64).round() as i64;
    if ticks == RINEX_EPOCH_TICKS_PER_S {
        (whole as i64 + 1, 0)
    } else {
        (whole as i64, ticks)
    }
}

/// The interval between two epochs for the `INTERVAL` record, or `None` if the
/// record cannot state it. Times in seconds since J2000 are held to about 0.1
/// microseconds, so the difference of two of them may miss the millisecond it
/// stands for by two steps of the epoch record.
fn rinex_interval_s(first_j2000_s: f64, second_j2000_s: f64) -> Option<f64> {
    const TICKS_PER_MS: i64 = RINEX_EPOCH_TICKS_PER_S / 1000;
    let (first_s, first_ticks) = rinex_epoch_ticks(first_j2000_s);
    let (second_s, second_ticks) = rinex_epoch_ticks(second_j2000_s);
    let ticks = second_s
        .checked_sub(first_s)?
        .checked_mul(RINEX_EPOCH_TICKS_PER_S)?
        .checked_add(second_ticks - first_ticks)?;
    let milliseconds = ticks
        .checked_add(TICKS_PER_MS / 2)?
        .div_euclid(TICKS_PER_MS);
    if milliseconds <= 0 || (ticks - milliseconds * TICKS_PER_MS).abs() > 2 {
        return None;
    }
    let interval_s = milliseconds as f64 / 1000.0;
    crate::rinex_common::writable_obs_interval_s(interval_s).then_some(interval_s)
}

fn obs_epoch_time(t_j2000_s: f64) -> ObsEpochTime {
    let (whole, ticks) = rinex_epoch_ticks(t_j2000_s);
    let (year, month, day, hour, minute, second) = civil_from_j2000_seconds(whole);
    ObsEpochTime {
        year: year as i32,
        month: month as u8,
        day: day as u8,
        hour: hour as u8,
        minute: minute as u8,
        second: (second * RINEX_EPOCH_TICKS_PER_S + ticks) as f64 / RINEX_EPOCH_TICKS_PER_S as f64,
    }
}

fn signal_map(signals: &[ScenarioSignal]) -> BTreeMap<GnssSystem, Vec<ScenarioSignal>> {
    let mut out: BTreeMap<GnssSystem, Vec<ScenarioSignal>> = BTreeMap::new();
    for signal in signals {
        out.entry(signal.system).or_default().push(signal.clone());
    }
    out
}

fn validate_identity(
    field: &'static str,
    expected: &ScenarioExternalProduct,
    actual: &ScenarioExternalProduct,
) -> Result<(), ScenarioError> {
    if expected == actual {
        Ok(())
    } else {
        Err(ScenarioError::ExternalSourceMismatch {
            field,
            expected: expected.label(),
            actual: actual.label(),
        })
    }
}

fn receiver_geodetic(position_ecef_m: [f64; 3]) -> Result<Wgs84Geodetic, ScenarioError> {
    let position = ItrfPositionM::new(position_ecef_m[0], position_ecef_m[1], position_ecef_m[2])
        .map_err(|error| ScenarioError::Frame(error.to_string()))?;
    itrf_to_geodetic(position).map_err(|error| ScenarioError::Frame(error.to_string()))
}

fn set_obs_value(values: &mut [ObsValue], codes: &[String], code: &str, value: f64) {
    if let Some(index) = codes.iter().position(|candidate| candidate == code) {
        values[index] = ObsValue {
            value: Some(value),
            lli: None,
            ssi: None,
        };
    }
}

fn push_unique_code(codes: &mut Vec<String>, code: &str) {
    if !codes.iter().any(|candidate| candidate == code) {
        codes.push(code.to_string());
    }
}

fn validate_code(code: &str, field: &'static str, first: u8) -> Result<(), ScenarioError> {
    if code.len() != 3 || code.as_bytes().first().copied() != Some(first) {
        return Err(invalid(field, "must be a three-character RINEX observable"));
    }
    if !code.bytes().all(|byte| byte.is_ascii_alphanumeric()) {
        return Err(invalid(field, "must be ASCII alphanumeric"));
    }
    Ok(())
}

fn map_field(error: validate::FieldError) -> ScenarioError {
    ScenarioError::InvalidInput {
        field: error.field(),
        reason: error.reason(),
    }
}

fn invalid(field: &'static str, reason: &'static str) -> ScenarioError {
    ScenarioError::InvalidInput { field, reason }
}

fn mix_seed(seed: u64, stream: u64) -> u64 {
    let mut value = seed ^ stream;
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn satellite_hash(sat: GnssSatelliteId) -> u64 {
    ((sat.system.letter() as u64) << 8) | u64::from(sat.prn)
}

/// Stable code of an observable-prediction error variant for a transcript.
fn observables_error_code(error: &ObservablesError) -> u64 {
    match error {
        ObservablesError::InvalidInput { .. } => 1,
        ObservablesError::NoEphemeris => 2,
        ObservablesError::Ephemeris(_) => 3,
        ObservablesError::Media(_) => 4,
    }
}

fn hash_u64(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
}

fn hash_str(hash: &mut u64, value: &str) {
    hash_u64(hash, value.len() as u64);
    for byte in value.as_bytes() {
        hash_u64(hash, u64::from(*byte));
    }
}

fn fingerprint_label(hash: u64) -> String {
    format!("sidereon-fnv64:{hash:016x}")
}

fn hash_f64(hash: &mut u64, value: f64) {
    hash_u64(hash, value.to_bits());
}

fn hash_clock_relativity(hash: &mut u64, relativity: crate::spp::ClockRelativity) {
    match relativity {
        crate::spp::ClockRelativity::NotApplicable => hash_u64(hash, 0),
        crate::spp::ClockRelativity::Term(term_s) => {
            hash_u64(hash, 1);
            hash_f64(hash, term_s);
        }
        crate::spp::ClockRelativity::Unavailable => hash_u64(hash, 2),
    }
}

#[cfg(all(test, sidereon_repo_tests))]
#[test]
fn transcript_tracks_configured_beidou_code_model() {
    use crate::rinex_nav::{BeidouSppSignal as Signal, BroadcastStore};
    use crate::spp::PseudorangeCode;

    let mut store = BroadcastStore::from_nav(include_str!(
        "../tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
    ))
    .unwrap();
    let record = store
        .records()
        .iter()
        .find(|r| r.satellite_id.system == GnssSystem::BeiDou)
        .unwrap();
    let sat = record.satellite_id;
    let t = crate::rinex_nav::toe_native_j2000_s(record) + 14.0;
    let epoch = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t).unwrap();
    let default = SourceTranscript::new(&store);
    let _ =
        default.beidou_spp_group_delay_s(sat, &epoch, PseudorangeCode::IonosphereFree, Some(1e-8));
    let _ = default.beidou_spp_carrier_hz();
    let default_digest = default.digest();

    store
        .set_beidou_spp_signals(Signal::B2i, Signal::B3i)
        .unwrap();
    let configured = SourceTranscript::new(&store);
    assert_eq!(
        configured.beidou_spp_group_delay_s(
            sat,
            &epoch,
            PseudorangeCode::IonosphereFree,
            Some(1e-8)
        ),
        store.beidou_spp_group_delay_s(sat, &epoch, PseudorangeCode::IonosphereFree, Some(1e-8))
    );
    assert_eq!(
        configured.beidou_spp_carrier_hz(),
        Signal::B2i.frequency_hz()
    );
    assert_ne!(configured.digest(), default_digest);

    // Keep the first carrier and its single-frequency delay fixed. A change
    // solely to the second carrier must still affect the placed-state digest.
    let mut record = *store
        .records()
        .iter()
        .find(|record| record.satellite_id == sat)
        .unwrap();
    record.group_delays = crate::rinex_nav::BroadcastGroupDelays::beidou(1e-8, -2e-8);
    let mut store = BroadcastStore::new(vec![record]).unwrap();
    let rtklib_epoch = crate::astro::time::RtklibEpoch::from_epoch_query(&epoch).unwrap();
    let source = SourceTranscript::new(&store);
    let a = source
        .try_rtklib_placed_satellite(sat, rtklib_epoch, 22e6)
        .unwrap()
        .unwrap();
    let digest = source.digest();
    store
        .set_beidou_spp_signals(Signal::B1i, Signal::B2i)
        .unwrap();
    let source = SourceTranscript::new(&store);
    let b = source
        .try_rtklib_placed_satellite(sat, rtklib_epoch, 22e6)
        .unwrap()
        .unwrap();
    assert_eq!(a.code_delay_m.to_bits(), b.code_delay_m.to_bits());
    assert_ne!(
        a.beidou_if_code_delay_m.to_bits(),
        b.beidou_if_code_delay_m.to_bits()
    );
    assert_ne!(source.digest(), digest);
}

#[cfg(test)]
mod tests {
    //! Provenance: scenario observation equations use the standard GNSS code
    //! range model `P = rho + c(dt_r - dt_s) + I + T + errors` described in
    //! Kaplan and Hegarty plus Misra and Enge. Clock-noise coefficient labels
    //! follow IEEE Std 1139-2008 through the in-crate clock-stability module.
    //! The specular multipath fixture uses the standard one-reflector sinusoid
    //! in carrier wavelength and elevation. The closed-loop tests are
    //! consistency checks against this crate's SPP model, not truth validation.

    use super::*;
    use crate::astro::time::civil::j2000_seconds;
    use crate::atmosphere::{IonexHeader, IonexMappingFunction, TecGridSamples};
    use crate::clock_stability::{allan_deviation_power_law_slope, overlapping_adev, AllanSeries};
    use crate::positioning::{solve, SolveInputs};
    use crate::rinex::observations::{observation_values, ObservationFilter, ObservationKind};
    use std::cell::RefCell;

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn precise_spp_wrappers_preserve_missing_clock_solution_bits() {
        use crate::ephemeris::{BroadcastEphemeris, Sp3};
        use crate::positioning::{
            solve_with_exact_epoch, spp_inputs_from_rinex_obs, RinexSppOptions, RinexSppSource,
        };
        use crate::quality::{fde_spp, FdeSppOptions};
        use crate::rinex::observations::{ObservationFile, SignalPolicy};
        use crate::spp::{Corrections, TransmitStateMemo, Ut1Tracked};
        use crate::staleness::{select_sp3, StalenessPolicy};

        let mut bytes =
            include_bytes!("../tests/fixtures/sp3/made_up_day_20201770000_01D_05M.sp3").to_vec();
        let epoch_marker = b"*  2020  6 25  0  5  0.00000000";
        let block = bytes
            .windows(epoch_marker.len())
            .position(|word| word == epoch_marker)
            .unwrap();
        let row = block
            + bytes[block..]
                .windows(5)
                .position(|word| word == b"\nPG07")
                .unwrap()
            + 1;
        bytes[row + 46..row + 60].copy_from_slice(b" 999999.999999");
        let products = [Sp3::parse(&bytes).unwrap()];
        let product = &products[0];
        let mut broadcast = BroadcastEphemeris::from_nav(include_str!(
            "../tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
        ))
        .unwrap();
        broadcast.set_selection_policy(
            crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference,
        );
        let obs = ObservationFile::parse(include_str!(
            "../tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"
        ))
        .unwrap();
        let options = RinexSppOptions::new(SignalPolicy {
            codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
        })
        .with_corrections(Corrections {
            ionosphere: false,
            troposphere: true,
        })
        .with_troposphere_model(crate::spp::TroposphereModel::Rtklib);
        let bare = RinexSppSource::with_broadcast_context(product, &broadcast);
        let exact = spp_inputs_from_rinex_obs(&obs, &bare, &options).unwrap()[1]
            .exact_solve_inputs()
            .unwrap();
        let selected = select_sp3(
            &products,
            exact.inputs.t_rx_j2000_s,
            StalenessPolicy::default(),
        )
        .unwrap();
        let identity = ScenarioExternalProduct {
            kind: ScenarioExternalProductKind::Sp3,
            product_id: "COD0MGXFIN".into(),
            content_digest: "ESBC".into(),
        };
        let declared = DeclaredScenarioSource::new(product, identity.clone());
        let transcript = SourceTranscript::new(product);
        let tracked = Ut1Tracked::new(product);
        let memo = TransmitStateMemo::new(product, exact.inputs.observations.len());
        let rinex = RinexSppSource::new(product);
        let inputs = [
            &selected as &dyn EphemerisSource,
            &declared,
            &transcript,
            &tracked,
            &memo,
            &rinex,
        ];

        let expected = solve_with_exact_epoch(&bare, &exact, false).unwrap();
        assert_eq!(
            expected.position.as_array()[0].to_bits(),
            0x414b544cd5d2bec5
        );
        assert_eq!(expected.used_sats.len(), 9);
        let check = |source: &dyn EphemerisSource| {
            let solved = solve_with_exact_epoch(source, &exact, false).unwrap();
            let protected =
                fde_spp(source, &exact.inputs, false, &FdeSppOptions::default()).unwrap();
            assert!(protected.excluded.is_empty());
            for actual in [solved, protected.solution] {
                assert_eq!(actual.used_sats, expected.used_sats);
                assert_eq!(
                    actual.position.as_array().map(f64::to_bits),
                    expected.position.as_array().map(f64::to_bits)
                );
                assert_eq!(actual.rx_clock_s.to_bits(), expected.rx_clock_s.to_bits());
                for (actual, expected) in actual
                    .pseudorange_variances_m2
                    .iter()
                    .zip(&expected.pseudorange_variances_m2)
                {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        };
        for source in inputs {
            check(&RinexSppSource::with_broadcast_context(source, &broadcast));
        }

        let wrapped_transcript = SourceTranscript::new(&bare);
        let initial_digest = wrapped_transcript.digest();
        assert_eq!(
            wrapped_transcript.nequick_g_arithmetic(),
            crate::ionex::NequickGArithmetic::Exact
        );
        assert_eq!(wrapped_transcript.digest(), initial_digest);
        let fast = crate::spp::NequickGArithmeticSource::new(
            &bare,
            crate::ionex::NequickGArithmetic::Fast,
        );
        let fast_transcript = SourceTranscript::new(&fast);
        assert_eq!(
            fast_transcript.nequick_g_arithmetic(),
            crate::ionex::NequickGArithmetic::Fast
        );
        assert_ne!(fast_transcript.digest(), initial_digest);
        check(&wrapped_transcript);
        assert_ne!(wrapped_transcript.digest(), initial_digest);
        check(&DeclaredScenarioSource::new(&bare, identity));
        check(&Ut1Tracked::new(&bare));
        check(&TransmitStateMemo::new(
            &bare,
            exact.inputs.observations.len(),
        ));
        check(&RinexSppSource::new(&bare));
    }

    struct RelativityTranscriptSource {
        scalar_result: crate::spp::ClockRelativity,
        state_result: crate::spp::ClockRelativity,
        exact_result: crate::spp::ClockRelativity,
        observable_result: crate::spp::ClockRelativity,
        positions: RefCell<Vec<[u64; 3]>>,
        exact_epochs: RefCell<Vec<crate::astro::time::ExactEpochQuery>>,
    }

    impl crate::spp::EphemerisSource for RelativityTranscriptSource {
        fn position_clock_at_j2000_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            None
        }

        fn clock_relativity_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> crate::spp::ClockRelativity {
            self.scalar_result
        }

        fn clock_relativity_for_state_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
            position_m: [f64; 3],
        ) -> crate::spp::ClockRelativity {
            self.positions
                .borrow_mut()
                .push(position_m.map(f64::to_bits));
            self.state_result
        }

        fn clock_relativity_for_state_at_epoch_query(
            &self,
            _sat: GnssSatelliteId,
            epoch: &crate::astro::time::ExactEpochQuery,
            position_m: [f64; 3],
        ) -> crate::spp::ClockRelativity {
            self.positions
                .borrow_mut()
                .push(position_m.map(f64::to_bits));
            self.exact_epochs.borrow_mut().push(epoch.clone());
            self.exact_result
        }
    }

    impl crate::observables::ObservableEphemerisSource for RelativityTranscriptSource {
        fn observable_state_at_j2000_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> Result<ObservableState, ObservablesError> {
            Err(ObservablesError::NoEphemeris)
        }

        fn clock_relativity_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> crate::spp::ClockRelativity {
            self.observable_result
        }
    }

    fn relativity_transcript_source(
        result: crate::spp::ClockRelativity,
    ) -> RelativityTranscriptSource {
        RelativityTranscriptSource {
            scalar_result: result,
            state_result: result,
            exact_result: result,
            observable_result: result,
            positions: RefCell::new(Vec::new()),
            exact_epochs: RefCell::new(Vec::new()),
        }
    }

    #[test]
    fn exact_transcript_preserves_epoch_and_nonfinite_selection_identity() {
        let source = relativity_transcript_source(crate::spp::ClockRelativity::NotApplicable);
        let satellite = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite");
        let first =
            crate::astro::time::ExactEpoch::new(1_000_000_000, 0).expect("valid first epoch");
        let second =
            crate::astro::time::ExactEpoch::new(1_000_000_000, 1).expect("valid second epoch");
        assert_eq!(first.j2000_seconds(), second.j2000_seconds());
        let clock_digest = |epoch| {
            let transcript = SourceTranscript::new(&source);
            assert!(
                crate::spp::EphemerisSource::try_transmit_epoch_clock_at_exact_epoch(
                    &transcript,
                    satellite,
                    epoch,
                    1_000_000_000.0,
                )
                .expect("valid clock query")
                .is_none()
            );
            transcript.digest()
        };
        assert_ne!(clock_digest(first), clock_digest(second));
        assert_eq!(clock_digest(first), clock_digest(first));
        let state_digest = |epoch, selection| {
            let transcript = SourceTranscript::new(&source);
            let before = transcript.digest();
            assert!(crate::spp::EphemerisSource::try_position_clock_group_delay_selected_at_exact_epoch(
                &transcript,
                satellite,
                epoch,
                selection,
            )
            .expect("source declines unavailable state")
            .is_none());
            assert_ne!(transcript.digest(), before);
            transcript.digest()
        };
        assert_ne!(
            state_digest(first, f64::NAN),
            state_digest(second, f64::NAN)
        );
        assert_ne!(
            state_digest(first, f64::NAN),
            state_digest(first, f64::INFINITY)
        );
        assert_eq!(state_digest(first, f64::NAN), state_digest(first, f64::NAN));
    }

    /// The transcript forwards the SSR corrections, the velocity and the clock's relativity
    /// declaration of the source it wraps, so a PPP solve through it still checks SSR
    /// biases, never differences across a correction boundary and adds no second
    /// relativistic term; a source without SSR corrections stays without them.
    #[test]
    fn source_transcript_forwards_ssr_corrections_and_velocity() {
        let nav = crate::ephemeris::BroadcastEphemeris::from_nav(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ssr/BRDC00WRD_S_20261820000_G30_G31.rnx"
        )))
        .expect("parse NAV fixture");
        let store = crate::ssr::SsrCorrectionStore::new();
        let ssr = crate::ssr::SsrCorrectedEphemeris::new(&nav, &store);
        let transcript = SourceTranscript::new(&ssr);
        let forwarded = transcript
            .ssr_corrections()
            .expect("the transcript forwards the SSR corrections");
        assert!(std::ptr::eq(forwarded.ssr_store(), &store));

        let sat = GnssSatelliteId::new(GnssSystem::Gps, 31).expect("valid satellite");
        let t = 836_222_400.0;
        let before = transcript.digest();
        assert_eq!(
            transcript.velocity_at_j2000_s(sat, t),
            Some(Err(ObservablesError::NoEphemeris)),
            "no correction and no fallback: the source declines the satellite"
        );
        assert_ne!(transcript.digest(), before, "the refusal is transcribed");

        // With a broadcast fallback the source has a state, and the transcript forwards its
        // velocity bit for bit.
        let fallback = crate::ssr::SsrCorrectedEphemeris::new(&nav, &store).with_fallback(
            crate::ssr::SsrFallbackPolicy {
                on_missing_correction: crate::ssr::MissingCorrectionAction::FallBackToBroadcast,
                regional: crate::ssr::RegionalPolicy::DeclineRegional,
            },
        );
        let fallback_transcript = SourceTranscript::new(&fallback);
        let direct = fallback
            .velocity_at_j2000_s(sat, t)
            .expect("the source defines its velocity")
            .expect("broadcast fallback velocity");
        let forwarded = fallback_transcript
            .velocity_at_j2000_s(sat, t)
            .expect("the transcript forwards the velocity")
            .expect("broadcast fallback velocity");
        assert_eq!(forwarded.map(f64::to_bits), direct.map(f64::to_bits));

        let query = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t)
            .expect("finite exact query");
        let selection_query = query
            .clone()
            .checked_add_binary_seconds(1.0e-30)
            .expect("finite sub-attosecond selection offset");
        let direct_state =
            crate::spp::EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
                &fallback,
                sat,
                &query,
                &selection_query,
            )
            .expect("source exact state query");
        let transcript_before_state = fallback_transcript.digest();
        let forwarded_state =
            crate::spp::EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
                &fallback_transcript,
                sat,
                &query,
                &selection_query,
            )
            .expect("transcript exact state query");
        assert_eq!(forwarded_state, direct_state);
        assert_ne!(fallback_transcript.digest(), transcript_before_state);
        let direct_clock = crate::spp::EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
            &fallback,
            sat,
            &query,
            &selection_query,
        )
        .expect("source exact clock query");
        let transcript_before_clock = fallback_transcript.digest();
        let forwarded_clock = crate::spp::EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
            &fallback_transcript,
            sat,
            &query,
            &selection_query,
        )
        .expect("transcript exact clock query");
        assert_eq!(forwarded_clock, direct_clock);
        assert_ne!(fallback_transcript.digest(), transcript_before_clock);

        let broadcast_transcript = SourceTranscript::new(&nav);
        assert!(broadcast_transcript.ssr_corrections().is_none());

        // The transcript answers whether the clock carries the relativistic term as the
        // source it wraps does, so a PPP solve through it adds no second term.
        assert!(transcript.clock_includes_relativity());
        assert!(broadcast_transcript.clock_includes_relativity());
    }

    #[derive(Clone, Copy)]
    enum RelativityTranscriptRoute {
        Scalar,
        State,
        ExactState,
        Observable,
    }

    fn relativity_digest_for(
        route: RelativityTranscriptRoute,
        result: crate::spp::ClockRelativity,
    ) -> String {
        let source = relativity_transcript_source(result);
        let transcript = SourceTranscript::new(&source);
        let satellite = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite");
        match route {
            RelativityTranscriptRoute::Scalar => {
                crate::spp::EphemerisSource::clock_relativity_s(&transcript, satellite, 90.0);
            }
            RelativityTranscriptRoute::State => {
                crate::spp::EphemerisSource::clock_relativity_for_state_s(
                    &transcript,
                    satellite,
                    90.0,
                    [1.0, 2.0, 3.0],
                );
            }
            RelativityTranscriptRoute::ExactState => {
                let epoch = crate::astro::time::ExactEpoch::new(90, 0)
                    .expect("valid exact epoch")
                    .query();
                crate::spp::EphemerisSource::clock_relativity_for_state_at_epoch_query(
                    &transcript,
                    satellite,
                    &epoch,
                    [1.0, 2.0, 3.0],
                );
            }
            RelativityTranscriptRoute::Observable => {
                crate::observables::ObservableEphemerisSource::clock_relativity_s(
                    &transcript,
                    satellite,
                    90.0,
                );
            }
        }
        transcript.digest()
    }

    #[test]
    fn source_transcript_distinguishes_relativity_variants_on_every_route() {
        let routes = [
            RelativityTranscriptRoute::Scalar,
            RelativityTranscriptRoute::State,
            RelativityTranscriptRoute::ExactState,
            RelativityTranscriptRoute::Observable,
        ];
        let results = [
            crate::spp::ClockRelativity::NotApplicable,
            crate::spp::ClockRelativity::Term(f64::NAN),
            crate::spp::ClockRelativity::Unavailable,
        ];

        for route in routes {
            let digests = results.map(|result| relativity_digest_for(route, result));
            assert_ne!(digests[0], digests[1]);
            assert_ne!(digests[0], digests[2]);
            assert_ne!(digests[1], digests[2]);
        }
    }

    #[test]
    fn source_transcript_forwards_and_hashes_state_relativity_position() {
        let mut source = relativity_transcript_source(crate::spp::ClockRelativity::NotApplicable);
        source.scalar_result = crate::spp::ClockRelativity::Unavailable;
        source.state_result = crate::spp::ClockRelativity::Term(17.0);
        source.exact_result = crate::spp::ClockRelativity::Term(19.0);
        let satellite = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite");
        let first_position = [1.0, 2.0, 3.0];
        let second_position = [1.0, 2.0, 4.0];
        let first_transcript = SourceTranscript::new(&source);
        assert_eq!(
            crate::spp::EphemerisSource::clock_relativity_for_state_s(
                &first_transcript,
                satellite,
                90.0,
                first_position,
            ),
            crate::spp::ClockRelativity::Term(17.0)
        );
        let first_digest = first_transcript.digest();
        let second_transcript = SourceTranscript::new(&source);
        crate::spp::EphemerisSource::clock_relativity_for_state_s(
            &second_transcript,
            satellite,
            90.0,
            second_position,
        );
        assert_ne!(first_digest, second_transcript.digest());
        assert_eq!(
            *source.positions.borrow(),
            vec![
                first_position.map(f64::to_bits),
                second_position.map(f64::to_bits)
            ]
        );

        let exact_epoch = crate::astro::time::ExactEpoch::new(90, 0)
            .expect("valid exact epoch")
            .query();
        let exact_transcript = SourceTranscript::new(&source);
        assert_eq!(
            crate::spp::EphemerisSource::clock_relativity_for_state_at_epoch_query(
                &exact_transcript,
                satellite,
                &exact_epoch,
                first_position,
            ),
            crate::spp::ClockRelativity::Term(19.0)
        );
        assert_eq!(*source.exact_epochs.borrow(), vec![exact_epoch]);
    }

    /// A scenario source declared over an SSR-corrected source keeps the SSR corrections
    /// that SSR bias application reads and the source's own velocity; over a broadcast
    /// source it stays without SSR corrections.
    #[test]
    fn declared_scenario_source_forwards_ssr_corrections_and_velocity() {
        use crate::ssr::SsrCorrectionSource;

        let nav = crate::ephemeris::BroadcastEphemeris::from_nav(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ssr/BRDC00WRD_S_20261820000_G30_G31.rnx"
        )))
        .expect("parse NAV fixture");
        let store = crate::ssr::SsrCorrectionStore::new();
        let fallback = crate::ssr::SsrFallbackPolicy {
            on_missing_correction: crate::ssr::MissingCorrectionAction::FallBackToBroadcast,
            regional: crate::ssr::RegionalPolicy::DeclineRegional,
        };
        let ssr =
            crate::ssr::SsrCorrectedEphemeris::new(&nav, &store).with_fallback(fallback.clone());
        let identity = product(ScenarioExternalProductKind::Broadcast, "ssr", "digest");
        let declared = DeclaredScenarioSource::new(&ssr, identity.clone());

        let forwarded = declared
            .ssr_corrections()
            .expect("the declared source forwards the SSR corrections");
        assert!(std::ptr::eq(forwarded.ssr_store(), &store));

        let sat = GnssSatelliteId::new(GnssSystem::Gps, 31).expect("valid satellite");
        let t = 836_222_400.0;
        let direct_solution = ssr.try_applied_orbit_clock_solution(sat, t);
        assert_eq!(
            forwarded.try_applied_orbit_clock_solution(sat, t),
            direct_solution,
            "bias checks see the solution the wrapped source applies"
        );

        let direct = ssr
            .velocity_at_j2000_s(sat, t)
            .expect("the source defines its velocity")
            .expect("broadcast fallback velocity");
        let through = declared
            .velocity_at_j2000_s(sat, t)
            .expect("the declared source forwards the velocity")
            .expect("broadcast fallback velocity");
        assert_eq!(through.map(f64::to_bits), direct.map(f64::to_bits));

        let sats = [sat, sat];
        let epochs = [t, t + 30.0];
        assert_eq!(
            declared.observable_states_at_j2000_s(&sats, &epochs),
            ssr.observable_states_at_j2000_s(&sats, &epochs)
        );
        assert_eq!(
            declared.observable_states_at_shared_j2000_s(&sats, t),
            ssr.observable_states_at_shared_j2000_s(&sats, t)
        );

        let broadcast = DeclaredScenarioSource::new(&nav, identity);
        assert!(broadcast.ssr_corrections().is_none());

        // Regression lock against the broadcast source's split-epoch velocity.
        // The transmission instant lies between adjacent binary64 J2000 seconds.
        let transmit = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t)
            .unwrap()
            .checked_add_binary_seconds(-0.071_234_567)
            .unwrap();
        let velocity = |source: &dyn ObservableEphemerisSource| {
            source
                .velocity_selected_at_epoch_query(sat, &transmit, t)
                .unwrap()
                .map(f64::to_bits)
        };
        let expected = velocity(&nav);
        let scalar = nav
            .velocity_selected_at_j2000_s(sat, transmit.j2000_seconds(), t)
            .unwrap()
            .unwrap();
        assert_ne!(expected, scalar.map(f64::to_bits));
        assert_eq!(velocity(&declared), expected);
        assert_eq!(velocity(&broadcast), expected);
        let transcript = SourceTranscript::new(&broadcast);
        let before = transcript.digest();
        assert_eq!(velocity(&transcript), expected);
        assert_ne!(before, transcript.digest());
        assert_eq!(velocity(&crate::spp::Ut1Tracked::new(&nav)), expected);
        let owned = crate::ssr::SsrCorrectedEphemerisOwned::new(
            std::sync::Arc::new(nav),
            std::sync::Arc::new(store),
        )
        .with_fallback(fallback);
        assert_eq!(velocity(&owned), expected);
    }

    /// Each coefficient set a source has, and the area of the NavIC L1 set, changes the
    /// digest.
    #[test]
    fn the_digest_holds_every_ionosphere_set() {
        use crate::spp::{
            BroadcastIonosphere, EphemerisSource, GalileoNequickCoeffs, KlobucharArea,
            KlobucharCoeffs, NavicL1Klobuchar,
        };

        struct Sets(BroadcastIonosphere);
        impl EphemerisSource for Sets {
            fn position_clock_at_j2000_s(
                &self,
                _: GnssSatelliteId,
                _: f64,
            ) -> Option<([f64; 3], f64)> {
                None
            }

            fn broadcast_ionosphere_at_gpst_j2000_s(&self, _: f64) -> BroadcastIonosphere {
                self.0
            }
        }
        let digest = |change: &dyn Fn(&mut BroadcastIonosphere)| {
            let mut sets = BroadcastIonosphere::default();
            change(&mut sets);
            let source = Sets(sets);
            let transcript = SourceTranscript::new(&source);
            assert_eq!(transcript.broadcast_ionosphere_at_gpst_j2000_s(0.0), sets);
            transcript.digest()
        };
        let set = KlobucharCoeffs::GPS_2004_01_01;
        let mut other = set;
        other.beta[3] += 1.0;
        let l1 = |coefficients, longitude_deg, latitude_deg| {
            let area = KlobucharArea::new(longitude_deg, latitude_deg);
            Some(NavicL1Klobuchar::new(coefficients, area))
        };
        let (lon, lat) = ([60.0, 105.0], [0.0, 40.0]);
        let digests = [
            digest(&|_| {}),
            digest(&|sets| sets.gps = Some(set)),
            digest(&|sets| sets.beidou = Some(set)),
            digest(&|sets| sets.qzss_wide_area = Some(set)),
            digest(&|sets| sets.qzss_japan_area = Some(set)),
            digest(&|sets| sets.navic = Some(set)),
            digest(&|sets| sets.galileo = Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR)),
            digest(&|sets| sets.navic_l1 = l1(set, lon, lat)),
            digest(&|sets| sets.navic_l1 = l1(other, lon, lat)),
            digest(&|sets| sets.navic_l1 = l1(set, [60.0, 100.0], lat)),
            digest(&|sets| sets.navic_l1 = l1(set, lon, [0.0, 30.0])),
        ];
        for (i, a) in digests.iter().enumerate() {
            for (j, b) in digests.iter().enumerate().skip(i + 1) {
                assert_ne!(a, b, "{i} and {j}");
            }
        }
    }

    #[test]
    fn wrapped_exact_velocity_rejects_nonfinite_components() {
        struct NonFiniteVelocity;

        impl ObservableEphemerisSource for NonFiniteVelocity {
            fn observable_state_at_j2000_s(
                &self,
                _sat: GnssSatelliteId,
                _t_j2000_s: f64,
            ) -> Result<ObservableState, ObservablesError> {
                Err(ObservablesError::NoEphemeris)
            }

            fn velocity_selected_at_epoch_query(
                &self,
                _sat: GnssSatelliteId,
                _epoch: &crate::astro::time::ExactEpochQuery,
                _selection_j2000_s: f64,
            ) -> Result<[f64; 3], ObservablesError> {
                Ok([0.0, f64::NAN, 0.0])
            }
        }

        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let epoch = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(0.0).unwrap();
        let declared = DeclaredScenarioSource::new(
            &NonFiniteVelocity,
            product(
                ScenarioExternalProductKind::Broadcast,
                "synthetic",
                "digest",
            ),
        );
        let transcript = SourceTranscript::new(&NonFiniteVelocity);
        let tracked = crate::spp::Ut1Tracked::new(&NonFiniteVelocity);
        let sources: [&dyn ObservableEphemerisSource; 3] = [&declared, &transcript, &tracked];
        for source in sources {
            assert_eq!(
                source.velocity_selected_at_epoch_query(sat, &epoch, 0.0),
                Err(ObservablesError::InvalidInput {
                    field: "satellite velocity_m_s",
                    kind: crate::observables::ObservablesInputErrorKind::NonFinite,
                })
            );
        }
    }

    fn product(
        kind: ScenarioExternalProductKind,
        id: &str,
        digest: &str,
    ) -> ScenarioExternalProduct {
        ScenarioExternalProduct {
            kind,
            product_id: id.to_string(),
            content_digest: digest.to_string(),
        }
    }

    fn constant_ionex(epoch_j2000_s: i64, tecu: f64) -> Ionex {
        constant_ionex_in(TimeScale::Gpst, epoch_j2000_s, tecu)
    }

    /// A one-map constant product whose map epoch is `epoch_j2000_s` read in
    /// `scale`.
    fn constant_ionex_in(scale: TimeScale, epoch_j2000_s: i64, tecu: f64) -> Ionex {
        let map = vec![vec![Some(tecu); 3]; 3];
        let (jd_whole, fraction) =
            crate::astro::time::civil::split_julian_date_from_j2000_seconds(epoch_j2000_s);
        let map_epoch = crate::astro::time::model::Instant::from_julian_date(
            scale,
            crate::astro::time::model::JulianDateSplit::new(jd_whole, fraction)
                .expect("valid split Julian date"),
        );
        Ionex::from_samples(TecGridSamples {
            map_epochs: vec![map_epoch],
            lat_nodes_deg: vec![90.0, 0.0, -90.0],
            lon_nodes_deg: vec![-180.0, 0.0, 180.0],
            dlat_deg: -90.0,
            dlon_deg: 180.0,
            shell_height_km: 450.0,
            base_radius_km: 6371.0,
            exponent: 0,
            tec_maps: vec![map],
            rms_maps: Vec::new(),
            height_maps: Vec::new(),
            header: IonexHeader::new(IonexMappingFunction::CosZ),
        })
        .expect("valid IONEX samples")
    }

    #[test]
    fn scenario_above_the_epoch_limit_is_refused() {
        let mut scenario = base_scenario();
        scenario.epochs.count = 3;
        let media = ScenarioMediaSources::default();
        let refused = |result: Result<SyntheticObservationSet, ScenarioError>| {
            matches!(
                result,
                Err(ScenarioError::InvalidInput {
                    field: "epochs.count",
                    reason: "too many samples",
                })
            )
        };
        assert!(refused(simulate_scenario_with_media_and_limit(
            &scenario, &media, 2
        )));
        assert_eq!(
            simulate_scenario_with_media_and_limit(&scenario, &media, 3).expect("simulation"),
            simulate_scenario(&scenario).expect("simulation")
        );
        assert_eq!(
            scenario.epochs.try_epochs_j2000_s(3).expect("epochs"),
            scenario.epochs.epochs_j2000_s()
        );

        assert_eq!(
            DEFAULT_MAX_SCENARIO_EPOCHS,
            if usize::BITS < 64 {
                12_201_611
            } else {
                780_903_144
            }
        );
        for count in [780_903_145, usize::MAX] {
            scenario.epochs.count = count;
            assert!(refused(simulate_scenario(&scenario)), "{count}");
        }
        assert!(matches!(
            scenario.epochs.try_epochs_j2000_s(u64::MAX),
            Err(ScenarioError::InvalidInput {
                field: "epochs.count",
                reason: "not enough memory for the samples",
            })
        ));
    }

    #[test]
    fn external_scenario_above_the_epoch_limit_is_refused() {
        let start_j2000_s = j2000_seconds(2026, 1, 1, 0, 0, 0.0);
        let satellites = gps_anchor_orbits(start_j2000_s);
        let source = SyntheticKeplerSource::new(satellites.clone()).expect("source");
        let media = ScenarioMediaSources::default();
        let mut identity = product(ScenarioExternalProductKind::Sp3, "synthetic-sp3", "pending");
        let mut scenario = base_scenario();
        scenario.epochs.count = 3;
        let constellation =
            |source: &ScenarioExternalProduct| ScenarioConstellation::ExternalProducts {
                source: source.clone(),
                satellites: satellites.iter().map(|sat| sat.satellite_id).collect(),
            };
        let too_many = |error: ScenarioError| {
            matches!(
                error,
                ScenarioError::InvalidInput {
                    field: "epochs.count",
                    reason: "too many samples",
                }
            )
        };

        scenario.constellation = constellation(&identity);
        let declared = DeclaredScenarioSource::new(&source, identity.clone());
        let fingerprint = |max_epochs| {
            scenario_source_transcript_fingerprint_with_limit(
                &scenario, &declared, &media, max_epochs,
            )
        };
        assert!(too_many(fingerprint(2).expect_err("three epochs")));
        let digest = fingerprint(3).expect("source fingerprint");
        assert_eq!(
            scenario_source_transcript_fingerprint(&scenario, &declared, &media)
                .expect("source fingerprint"),
            digest
        );

        identity.content_digest = digest;
        scenario.constellation = constellation(&identity);
        let declared = DeclaredScenarioSource::new(&source, identity);
        let simulate = |max_epochs| {
            simulate_scenario_with_source_media_and_limit(&scenario, &declared, &media, max_epochs)
        };
        assert!(too_many(simulate(2).expect_err("three epochs")));
        let set = simulate(3).expect("simulation");
        assert_eq!(set.receiver_truth.len(), 3);
        assert_eq!(
            simulate_scenario_with_source(&scenario, &declared).expect("simulation"),
            set
        );
    }

    fn base_scenario() -> Scenario {
        let start_j2000_s = j2000_seconds(2026, 1, 1, 0, 0, 0.0);
        Scenario {
            schema_version: SCENARIO_SCHEMA_VERSION,
            seed: DEFAULT_SCENARIO_SEED,
            epochs: ScenarioEpochRange {
                start_j2000_s,
                count: 2,
                cadence_s: 30.0,
            },
            receiver: ScenarioReceiver::StaticGeodetic {
                position: ScenarioGeodeticPosition {
                    lat_rad: 0.0,
                    lon_rad: 0.0,
                    height_m: 0.0,
                },
            },
            constellation: ScenarioConstellation::SyntheticKeplerian {
                satellites: gps_anchor_orbits(start_j2000_s),
            },
            signals: vec![ScenarioSignal::l1_ca(GnssSystem::Gps)],
            error_budget: ScenarioErrorBudget {
                elevation_mask_deg: -5.0,
                ..ScenarioErrorBudget::default()
            },
        }
    }

    fn gps_anchor_orbits(epoch_j2000_s: f64) -> Vec<SyntheticKeplerOrbit> {
        let a = 26_560_000.0;
        let u60 = core::f64::consts::PI / 3.0;
        [
            (1, 0.0, 0.0, 0.0),
            (2, 0.0, 0.0, u60),
            (3, 0.0, 0.0, -u60),
            (4, 0.0, core::f64::consts::FRAC_PI_2, u60),
            (5, 0.0, core::f64::consts::FRAC_PI_2, -u60),
        ]
        .into_iter()
        .map(
            |(prn, raan_rad, inclination_rad, mean_anomaly_rad)| SyntheticKeplerOrbit {
                satellite_id: GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS PRN"),
                semi_major_axis_m: a,
                eccentricity: 0.0,
                inclination_rad,
                raan_rad,
                arg_perigee_rad: 0.0,
                mean_anomaly_rad,
                epoch_j2000_s,
                clock_bias_s: 0.0,
                clock_drift_s_s: 0.0,
            },
        )
        .collect()
    }

    #[test]
    fn schema_round_trips_through_json() {
        let mut scenario = base_scenario();
        scenario.error_budget.ionosphere = ScenarioIonosphereModel::SuppliedIonex {
            source: product(
                ScenarioExternalProductKind::Ionex,
                "fixture.ionex",
                "sha256:ionex-fixture",
            ),
        };
        let json = serde_json::to_string(&scenario).expect("serialize scenario");
        let reparsed: Scenario = serde_json::from_str(&json).expect("parse scenario");
        assert_eq!(reparsed, scenario);
        reparsed.validate().expect("valid scenario");
    }

    #[test]
    fn deterministic_runs_match_and_terms_sum_to_composite_bits() {
        let mut scenario = base_scenario();
        scenario.error_budget.receiver_clock = ScenarioClockModel {
            enabled: true,
            bias_s: 1.0e-7,
            drift_s_s: 1.0e-10,
            power_law_coefficients: [1.0e-24, 1.0e-26, 1.0e-22, 1.0e-26, 1.0e-28],
        };
        scenario.error_budget.thermal_noise = ScenarioThermalNoise {
            enabled: true,
            pseudorange_sigma_m: 0.25,
            carrier_phase_sigma_m: 0.002,
            doppler_sigma_hz: 0.02,
        };
        scenario.error_budget.multipath = ScenarioSpecularMultipath {
            enabled: true,
            amplitude_m: 0.15,
            reflector_height_m: 1.25,
            phase_rad: 0.3,
        };

        let first = simulate_scenario(&scenario).expect("simulate first");
        let second = simulate_scenario(&scenario).expect("simulate second");
        assert_eq!(
            first.determinism_fingerprint(),
            second.determinism_fingerprint()
        );
        assert_eq!(first, second);

        for index in 0..first.observation_count() {
            let sum = first
                .truth_terms
                .pseudorange_sum_m(index)
                .expect("term index");
            assert_eq!(
                sum.to_bits(),
                first.observations.pseudorange_m[index].to_bits(),
                "term sum at observation {index}"
            );
            let sum = first
                .truth_terms
                .carrier_phase_sum_cycles(index)
                .expect("phase term index");
            assert_eq!(
                sum.to_bits(),
                first.observations.carrier_phase_cycles[index].to_bits(),
                "phase term sum at observation {index}"
            );
            let sum = first
                .truth_terms
                .doppler_sum_hz(index)
                .expect("doppler term index");
            assert_eq!(
                sum.to_bits(),
                first.observations.doppler_hz[index].to_bits(),
                "doppler term sum at observation {index}"
            );
        }
    }

    #[test]
    fn scenario_clock_white_fm_matches_in_repo_power_law_oracle() {
        let mut clock = ClockSynth::new(
            ScenarioClockModel {
                enabled: true,
                bias_s: 0.0,
                drift_s_s: 0.0,
                power_law_coefficients: [0.0, 0.0, 1.0e-20, 0.0, 0.0],
            },
            mix_seed(DEFAULT_SCENARIO_SEED, 0x1139),
        );
        let mut frequency = Vec::with_capacity(4096);
        for index in 0..4096 {
            frequency.push(clock.sample(index as f64).rate_s_s);
        }
        let factors = [1, 2, 4, 8, 16, 32, 64, 128];
        let adev = overlapping_adev(AllanSeries::FractionalFrequency(&frequency), 1.0, &factors)
            .expect("overlapping ADEV");
        let slope = (libm::log(adev.deviation[5]) - libm::log(adev.deviation[1]))
            / (libm::log(adev.tau_s[5]) - libm::log(adev.tau_s[1]));
        assert!(
            (slope - allan_deviation_power_law_slope(PowerLawNoiseType::WhiteFM)).abs() < 0.25,
            "white-FM Allan deviation slope {slope:e}"
        );
        let expected_tau1 = (1.0e-20_f64 / (2.0 * adev.tau_s[0])).sqrt();
        let ratio = adev.deviation[0] / expected_tau1;
        assert!(
            (0.5..1.5).contains(&ratio),
            "white-FM tau-1 Allan deviation ratio {ratio:e}"
        );
    }

    #[test]
    fn rinex_export_reparses_to_same_observables() {
        let set = simulate_scenario(&base_scenario()).expect("simulate");
        let rinex = set.to_rinex_observation_file();
        let text = rinex.to_rinex_string().expect("serialize generated RINEX");
        let reparsed = RinexObs::parse(&text).expect("parse generated RINEX");
        assert_eq!(reparsed, rinex);
        let sat = set.observations.satellite_id[0];
        let codes = rinex.header.obs_codes.get(&sat.system).expect("codes");
        let code_index = codes
            .iter()
            .position(|code| code == &set.observations.code_observable[0])
            .expect("code index");
        let exported = rinex.epochs[0].sats[&sat][code_index]
            .value
            .expect("exported value");
        assert_eq!(
            exported.to_bits(),
            round_rinex(set.observations.pseudorange_m[0]).to_bits()
        );

        let rows = observation_values(&reparsed, &reparsed.epochs()[0], &ObservationFilter::all())
            .expect("observation rows");
        let pseudorange_count = rows
            .iter()
            .flat_map(|(_, rows)| rows)
            .filter(|row| row.kind == ObservationKind::Pseudorange && row.value.is_some())
            .count();
        assert_eq!(
            pseudorange_count,
            set.observations.epoch_offsets[1] - set.observations.epoch_offsets[0]
        );
    }

    #[test]
    fn rinex_export_of_an_ordinary_receiver_position_reads_back() {
        for (lat_deg, lon_deg, height_m) in [
            (52.379_3_f64, 13.066_1_f64, 144.417_3_f64),
            (-33.429_1, -70.668_7, 723.061_9),
            (0.000_1, 179.999_9, -3.2),
        ] {
            let mut scenario = base_scenario();
            scenario.receiver = ScenarioReceiver::StaticGeodetic {
                position: ScenarioGeodeticPosition {
                    lat_rad: lat_deg.to_radians(),
                    lon_rad: lon_deg.to_radians(),
                    height_m,
                },
            };
            scenario.error_budget.elevation_mask_deg = -90.0;
            let set = simulate_scenario(&scenario).expect("simulate");
            let truth = set.receiver_truth[0].position_ecef_m;
            let product = set.to_rinex_observation_file();
            let stated = product.header.approx_position_m.expect("position");
            assert_ne!(stated, truth, "the case needs a position to round");
            for (stated, truth) in stated.into_iter().zip(truth) {
                assert!((stated - truth).abs() <= 0.000_051, "{stated} {truth}");
            }
            let text = set.to_rinex_string().expect("serialize generated RINEX");
            assert_eq!(RinexObs::parse(&text).expect("parse"), product);
        }
    }

    #[test]
    fn rinex_export_of_epochs_between_seconds_reads_back() {
        let whole = base_scenario().epochs.start_j2000_s;
        for (start_offset_s, cadence_s, interval_s) in [
            (0.0, 0.1, Some(0.1)),
            (0.3, 0.05, Some(0.05)),
            (59.999_999_98, 1.0, Some(1.0)),
            (0.123_456_7, 30.0, Some(30.0)),
            // The record has three decimals and ten columns.
            (0.0, 1.0 / 3.0, None),
            (0.0, 0.000_5, None),
            (0.0, 2_000_000.0, None),
        ] {
            let mut scenario = base_scenario();
            scenario.epochs.start_j2000_s = whole + start_offset_s;
            scenario.epochs.cadence_s = cadence_s;
            scenario.epochs.count = 3;
            scenario.error_budget.elevation_mask_deg = -90.0;
            let set = simulate_scenario(&scenario).expect("simulate");
            let product = set.to_rinex_observation_file();
            assert_eq!(product.header.interval_s, interval_s, "{cadence_s}");
            let text = set.to_rinex_string().expect("serialize generated RINEX");
            assert_eq!(RinexObs::parse(&text).expect("parse"), product);
        }
    }

    #[test]
    fn rinex_epoch_that_rounds_to_a_full_minute_carries() {
        let day = j2000_seconds(2025, 12, 31, 23, 59, 59.0);
        let time = obs_epoch_time(day + 0.999_999_96);
        assert_eq!(
            (time.year, time.month, time.day, time.hour, time.minute),
            (2026, 1, 1, 0, 0)
        );
        assert_eq!(time.second, 0.0);
    }

    #[test]
    fn multiple_signals_per_constellation_survive_arrays_and_rinex() {
        let mut scenario = base_scenario();
        scenario.epochs.count = 1;
        scenario.signals.push(ScenarioSignal {
            system: GnssSystem::Gps,
            code_observable: "C2W".to_string(),
            phase_observable: "L2W".to_string(),
            doppler_observable: "D2W".to_string(),
            carrier_hz: 1_227_600_000.0,
            carrier_phase_bias_cycles: 12.0,
        });
        let set = simulate_scenario(&scenario).expect("simulate");
        assert_eq!(set.observation_count(), scenario.satellites().len() * 2);

        let rinex = set.to_rinex_observation_file();
        let gps_codes = rinex
            .header
            .obs_codes
            .get(&GnssSystem::Gps)
            .expect("GPS codes");
        assert!(gps_codes.iter().any(|code| code == "C1C"));
        assert!(gps_codes.iter().any(|code| code == "C2W"));
        assert_eq!(rinex.epochs[0].sats.len(), scenario.satellites().len());
        for values in rinex.epochs[0].sats.values() {
            let filled_pseudorange = gps_codes
                .iter()
                .zip(values.iter())
                .filter(|(code, value)| code.starts_with('C') && value.value.is_some())
                .count();
            assert_eq!(filled_pseudorange, 2);
        }
    }

    #[test]
    fn kinematic_receiver_velocity_contributes_to_doppler_terms() {
        let mut moving = base_scenario();
        moving.epochs.count = 1;
        let position = ScenarioGeodeticPosition {
            lat_rad: 0.0,
            lon_rad: 0.0,
            height_m: 0.0,
        };
        moving.receiver = ScenarioReceiver::KinematicWaypoints {
            waypoints: vec![
                ScenarioReceiverWaypoint {
                    offset_s: 0.0,
                    position,
                    velocity_ecef_m_s: Some([100.0, 0.0, 0.0]),
                },
                ScenarioReceiverWaypoint {
                    offset_s: 30.0,
                    position,
                    velocity_ecef_m_s: Some([100.0, 0.0, 0.0]),
                },
            ],
        };
        let mut static_scenario = base_scenario();
        static_scenario.epochs.count = 1;

        let moving_set = simulate_scenario(&moving).expect("simulate moving");
        let static_set = simulate_scenario(&static_scenario).expect("simulate static");
        let delta_hz =
            moving_set.observations.doppler_hz[0] - static_set.observations.doppler_hz[0];
        assert_eq!(
            delta_hz.to_bits(),
            moving_set.truth_terms.doppler_receiver_motion_hz[0].to_bits()
        );
        assert!(delta_hz.abs() > 100.0);
    }

    #[test]
    fn receiver_clock_drift_contributes_to_doppler_terms() {
        let mut scenario = base_scenario();
        scenario.epochs.count = 1;
        scenario.error_budget.receiver_clock = ScenarioClockModel {
            enabled: true,
            bias_s: 0.0,
            drift_s_s: 1.0e-10,
            power_law_coefficients: [0.0; 5],
        };
        let set = simulate_scenario(&scenario).expect("simulate");
        let expected = -1.0e-10 * F_L1_HZ;
        assert_eq!(
            set.truth_terms.doppler_receiver_clock_hz[0].to_bits(),
            expected.to_bits()
        );
        assert_eq!(
            set.truth_terms
                .doppler_sum_hz(0)
                .expect("doppler sum")
                .to_bits(),
            set.observations.doppler_hz[0].to_bits()
        );
    }

    #[test]
    fn external_source_identity_is_checked() {
        let start_j2000_s = j2000_seconds(2026, 1, 1, 0, 0, 0.0);
        let satellites = gps_anchor_orbits(start_j2000_s);
        let source = SyntheticKeplerSource::new(satellites.clone()).expect("source");
        let mut identity = product(ScenarioExternalProductKind::Sp3, "synthetic-sp3", "pending");
        let mut scenario = base_scenario();
        scenario.constellation = ScenarioConstellation::ExternalProducts {
            source: identity.clone(),
            satellites: satellites.iter().map(|sat| sat.satellite_id).collect(),
        };
        let declared = DeclaredScenarioSource::new(&source, identity.clone());
        identity.content_digest = scenario_source_transcript_fingerprint(
            &scenario,
            &declared,
            &ScenarioMediaSources::default(),
        )
        .expect("source fingerprint");
        scenario.constellation = ScenarioConstellation::ExternalProducts {
            source: identity.clone(),
            satellites: satellites.iter().map(|sat| sat.satellite_id).collect(),
        };
        let declared = DeclaredScenarioSource::new(&source, identity.clone());
        simulate_scenario_with_source(&scenario, &declared).expect("matching identity");

        let mut changed_satellites = satellites.clone();
        changed_satellites[0].semi_major_axis_m += 10.0;
        let changed_source = SyntheticKeplerSource::new(changed_satellites).expect("source");
        let mismatched_data = DeclaredScenarioSource::new(&changed_source, identity.clone());
        let err =
            simulate_scenario_with_source(&scenario, &mismatched_data).expect_err("data mismatch");
        assert!(matches!(err, ScenarioError::ExternalSourceMismatch { .. }));

        let wrong = DeclaredScenarioSource::new(
            &source,
            product(
                ScenarioExternalProductKind::Broadcast,
                "other",
                "sha256:other",
            ),
        );
        let err = simulate_scenario_with_source(&scenario, &wrong).expect_err("mismatch");
        assert!(matches!(err, ScenarioError::ExternalSourceMismatch { .. }));
    }

    /// Regression lock of this crate's own source fingerprint, which no reference
    /// computes: the digest [`scenario_source_transcript_fingerprint`] gives for a static
    /// receiver at 11:00:00 and 11:00:30 GPST on 2020-06-24 over the committed GRG SP3
    /// product and BRDM broadcast file. The fingerprint hashes every ephemeris query the
    /// simulation makes, each with its tag, epochs and answer, so these literals change
    /// whenever the queries [`predict`] makes or their answers change. A scenario that
    /// declares the digest is accepted by [`simulate_scenario_with_source`], and the
    /// same scenario declaring another digest is refused.
    #[test]
    fn committed_product_source_fingerprints_are_locked() {
        let fixture = |name: &str| {
            let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
            std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
        };
        let sp3 =
            crate::ephemeris::Sp3::parse(&fixture("sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"))
                .expect("parse SP3 fixture");
        let nav_text = String::from_utf8(fixture("nav/BRDM00DLR_S_20201760000_01D_MN.rnx"))
            .expect("NAV fixture text");
        let mut nav =
            crate::ephemeris::BroadcastEphemeris::from_nav(&nav_text).expect("parse NAV fixture");
        // The locked transcript was made with this selection.
        nav.set_selection_policy(
            crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference,
        );
        let scenario = |kind: ScenarioExternalProductKind, id: &str, digest: &str| {
            let satellites = [(GnssSystem::Gps, 5), (GnssSystem::Galileo, 11)]
                .into_iter()
                .map(|(system, prn)| GnssSatelliteId::new(system, prn).expect("satellite"))
                .collect();
            Scenario {
                schema_version: SCENARIO_SCHEMA_VERSION,
                seed: DEFAULT_SCENARIO_SEED,
                epochs: ScenarioEpochRange {
                    start_j2000_s: 646_268_400.0,
                    count: 2,
                    cadence_s: 30.0,
                },
                receiver: ScenarioReceiver::StaticGeodetic {
                    position: ScenarioGeodeticPosition {
                        lat_rad: 0.88,
                        lon_rad: 0.22,
                        height_m: 300.0,
                    },
                },
                constellation: ScenarioConstellation::ExternalProducts {
                    source: product(kind, id, digest),
                    satellites,
                },
                signals: vec![
                    ScenarioSignal::l1_ca(GnssSystem::Gps),
                    ScenarioSignal::l1_ca(GnssSystem::Galileo),
                ],
                error_budget: ScenarioErrorBudget {
                    elevation_mask_deg: -90.0,
                    ..ScenarioErrorBudget::default()
                },
            }
        };
        fn check<E: EphemerisSource + ObservableEphemerisSource>(
            scenario: &dyn Fn(ScenarioExternalProductKind, &str, &str) -> Scenario,
            kind: ScenarioExternalProductKind,
            id: &str,
            source: &E,
            locked: &str,
        ) {
            let pending = scenario(kind, id, "pending");
            let declared = DeclaredScenarioSource::new(source, product(kind, id, "pending"));
            let digest = scenario_source_transcript_fingerprint(
                &pending,
                &declared,
                &ScenarioMediaSources::default(),
            )
            .expect("source fingerprint");
            assert_eq!(digest, locked, "{id}");

            let identity = product(kind, id, locked);
            let set = simulate_scenario_with_source(
                &scenario(kind, id, locked),
                &DeclaredScenarioSource::new(source, identity.clone()),
            )
            .expect("the locked digest is accepted");
            assert_eq!(set.observation_count(), 4, "{id}");
            let stale = product(kind, id, "sidereon-fnv64:0000000000000000");
            let err = simulate_scenario_with_source(
                &scenario(kind, id, &stale.content_digest),
                &DeclaredScenarioSource::new(source, stale),
            )
            .expect_err("another digest is refused");
            assert!(
                matches!(err, ScenarioError::ExternalSourceMismatch { ref actual, .. } if actual == locked),
                "{id}: {err:?}"
            );
        }
        check(
            &scenario,
            ScenarioExternalProductKind::Sp3,
            "GRG0MGXFIN_20201760000_01D_15M_ORB.SP3",
            &sp3,
            "sidereon-fnv64:1fdc529522fa58a4",
        );
        check(
            &scenario,
            ScenarioExternalProductKind::Broadcast,
            "BRDM00DLR_S_20201760000_01D_MN.rnx",
            &nav,
            "sidereon-fnv64:b1ba644369c9b136",
        );
    }

    #[test]
    fn supplied_ionex_requires_matching_media_and_contributes_terms() {
        let mut scenario = base_scenario();
        scenario.epochs.count = 1;
        let epoch_s = scenario.epochs.start_j2000_s.round() as i64;
        let ionex = constant_ionex(epoch_s, 12.0);
        let identity = product(
            ScenarioExternalProductKind::Ionex,
            "synthetic-ionex",
            &ionex_content_fingerprint(&ionex).expect("writable IONEX"),
        );
        scenario.error_budget.ionosphere = ScenarioIonosphereModel::SuppliedIonex {
            source: identity.clone(),
        };

        let missing = simulate_scenario(&scenario).expect_err("IONEX media required");
        assert!(matches!(missing, ScenarioError::ExternalIonosphereRequired));

        let media = ScenarioMediaSources {
            ionex: Some(DeclaredIonexSource::new(&ionex, &identity)),
        };
        let set = simulate_scenario_with_media(&scenario, &media).expect("simulate with IONEX");
        assert!(set.truth_terms.ionosphere_m[0] > 0.0);
        assert!(
            set.truth_terms.carrier_phase_ionosphere_cycles[0] < 0.0,
            "carrier phase ionosphere has opposite sign"
        );

        let wrong_identity = product(ScenarioExternalProductKind::Ionex, "other", "sha256:other");
        let wrong_media = ScenarioMediaSources {
            ionex: Some(DeclaredIonexSource::new(&ionex, &wrong_identity)),
        };
        let err = simulate_scenario_with_media(&scenario, &wrong_media).expect_err("mismatch");
        assert!(matches!(err, ScenarioError::ExternalSourceMismatch { .. }));

        // The map built at the same physical instant in UTC, 18 s earlier by
        // the clock in 2026, is the same product and gives the same terms.
        let utc_ionex = constant_ionex_in(TimeScale::Utc, epoch_s - 18, 12.0);
        assert_eq!(utc_ionex, ionex);
        let utc_media = ScenarioMediaSources {
            ionex: Some(DeclaredIonexSource::new(&utc_ionex, &identity)),
        };
        let utc_set =
            simulate_scenario_with_media(&scenario, &utc_media).expect("simulate with UTC map");
        assert_eq!(
            utc_set.truth_terms.ionosphere_m[0].to_bits(),
            set.truth_terms.ionosphere_m[0].to_bits()
        );
    }

    #[test]
    fn supplied_ionex_gives_a_term_for_a_receiver_on_the_mean_earth_sphere() {
        // On the equator at ECEF radius 6371 km, the mean-Earth sphere, the
        // WGS84 height is about -7137 m, below RTKLIB's lowest IONEX height
        // of -1000 m. Every line of sight from there crosses the shell.
        let on_sphere =
            itrf_to_geodetic(ItrfPositionM::new(6_371_000.0, 0.0, 0.0).expect("ECEF position"))
                .expect("geodetic position");
        assert!(
            (on_sphere.height_m + 7_137.0).abs() < 1.0e-6,
            "{}",
            on_sphere.height_m
        );
        let mut scenario = base_scenario();
        scenario.epochs.count = 1;
        scenario.receiver = ScenarioReceiver::StaticGeodetic {
            position: ScenarioGeodeticPosition {
                lat_rad: on_sphere.lat_rad,
                lon_rad: on_sphere.lon_rad,
                height_m: on_sphere.height_m,
            },
        };
        let epoch_s = scenario.epochs.start_j2000_s.round() as i64;
        let tecu = 12.0;
        let ionex = constant_ionex(epoch_s, tecu);
        let identity = product(
            ScenarioExternalProductKind::Ionex,
            "synthetic-ionex",
            &ionex_content_fingerprint(&ionex).expect("writable IONEX"),
        );
        scenario.error_budget.ionosphere = ScenarioIonosphereModel::SuppliedIonex {
            source: identity.clone(),
        };
        let media = ScenarioMediaSources {
            ionex: Some(DeclaredIonexSource::new(&ionex, &identity)),
        };

        let set = simulate_scenario_with_media(&scenario, &media)
            .expect("an ionosphere term on the mean-Earth sphere");
        let receiver = set.receiver_truth[0].position_ecef_m;
        assert!(
            (norm3(receiver) - 6_371_000.0).abs() < 1.0e-6,
            "{receiver:?}"
        );
        // Every satellite above the mask has a term at least the vertical
        // delay, since the obliquity factor is at least 1.
        let f_l1 = 1_575_420_000.0;
        let vertical_m = 40.3e16 / (f_l1 * f_l1) * tecu;
        assert!(set.observation_count() > 0);
        for (index, term) in set.truth_terms.ionosphere_m.iter().enumerate() {
            assert!(
                term.is_finite() && *term >= vertical_m * (1.0 - 1.0e-12),
                "observation {index}: {term} against a vertical {vertical_m}"
            );
        }
    }

    #[test]
    fn synthetic_kepler_source_has_fixed_geometry_anchor() {
        let scenario = base_scenario();
        let ScenarioConstellation::SyntheticKeplerian { satellites } = &scenario.constellation
        else {
            panic!("synthetic scenario expected");
        };
        let source = SyntheticKeplerSource::new(satellites.clone()).expect("source");
        let sat = satellites[0].satellite_id;
        let state = source
            .state_at_j2000_s(sat, scenario.epochs.start_j2000_s)
            .expect("state");
        assert!((state.position_ecef_m[0] - 26_560_000.0).abs() < 1.0e-8);
        assert!(state.position_ecef_m[1].abs() < 1.0e-8);
        assert!(state.position_ecef_m[2].abs() < 1.0e-8);

        let receiver = geodetic_to_itrf(
            ScenarioGeodeticPosition {
                lat_rad: 0.0,
                lon_rad: 0.0,
                height_m: 0.0,
            }
            .to_wgs84()
            .expect("geodetic"),
        )
        .expect("ecef")
        .as_array();
        let geometric = norm3(sub3(state.position_ecef_m, receiver));
        assert!((geometric - 20_181_863.0).abs() < 1.0e-6);
    }

    #[test]
    fn clean_scenario_spp_recovers_truth_to_numerical_precision() {
        let scenario = base_scenario();
        let set = simulate_scenario(&scenario).expect("simulate");
        let ScenarioConstellation::SyntheticKeplerian { satellites } = &scenario.constellation
        else {
            panic!("synthetic scenario expected");
        };
        let source = SyntheticKeplerSource::new(satellites.clone()).expect("source");
        let truth = set.receiver_truth[0];
        let inputs = SolveInputs {
            observations: set.spp_observations_for_epoch(0),
            t_rx_j2000_s: truth.t_rx_j2000_s,
            t_rx_second_of_day_s: 0.0,
            day_of_year: 1.0,
            initial_guess: [
                truth.position_ecef_m[0],
                truth.position_ecef_m[1],
                truth.position_ecef_m[2],
                truth.clock_m,
            ],
            corrections: Corrections::NONE,
            ..SolveInputs::default()
        };
        let solved = solve(&source, &inputs, false).expect("SPP solution");
        let delta = norm3(sub3(solved.position.as_array(), truth.position_ecef_m));
        assert!(
            delta < 1.0e-5,
            "closed-loop consistency position delta {delta}"
        );
        assert!(
            (solved.rx_clock_s - truth.clock_m / C_M_S).abs() < 1.0e-12,
            "closed-loop consistency clock"
        );
    }
}
