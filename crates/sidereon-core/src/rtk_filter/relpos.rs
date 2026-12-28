//! RTKLIB demo5 `75a2e562` relative positioning (`rtkpos` and `relpos`).
//!
//! [`RtklibRelpos`] carries RTKLIB's `rtk_t` filter from epoch to epoch: the
//! position and single-difference carrier-phase bias states with their
//! covariance, the fixed states, and the per-satellite slip, lock, outage and
//! fix flags. Each [`RtklibRelpos::update`] runs what `rtkpos` runs after its
//! single-point solution and what `relpos` runs after `satposs`: the
//! zero-difference residuals (`zdres`), the temporal update (`udstate`: `udpos`
//! and `udbias` with the code, loss-of-lock and geometry-free slip detectors),
//! the double-difference residuals (`ddres`), the Kalman update (`filter`,
//! with RTKLIB's scaled-pivot `matinv`), ambiguity resolution
//! (`manage_amb_LAMBDA` and `resamb_LAMBDA`, with
//! [`crate::ils::lambda_ils_search`] as RTKLIB `lambda`) and the fix-and-hold
//! update (`holdamb`), in RTKLIB's order of operations.
//!
//! The epoch supplies what RTKLIB computes before `relpos` forms its residuals:
//! the rover single-point solution (`pntpos`) and each observation's satellite
//! position, clock, ephemeris variance and health (`satposs`).
//!
//! The filter covers RTKLIB's static and kinematic modes without receiver
//! dynamics, with broadcast or no ionosphere correction and the Saastamoinen
//! hydrostatic troposphere correction (no estimated atmosphere), optionally
//! disabled through [`RelposOptions::hydrostatic_troposphere`], with or without the
//! solid Earth tide and with receiver antenna offsets but without phase-centre
//! variations, without Doppler slip detection, SNR masks or a baseline-length
//! constraint, and with GLONASS ambiguities left float or resolved as RTKLIB's
//! `pos2-gloarmode` on resolves them.

// The loops keep RTKLIB's index arithmetic over its flat column-major arrays.
#![allow(clippy::needless_range_loop)]

use crate::astro::time::RtklibEpoch;
use crate::constants::{C_M_S, WGS84_A_M};
use crate::estimation::substrate::frames::{rtklib_ecef2pos, rtklib_geodist, rtklib_satazel};
use crate::frame::Wgs84Geodetic;
use crate::id::GnssSystem;
use crate::tropo::{niell_mapping, rtklib_tropmodel_m};

use super::relpos_tide::solid_tide_displacement;

/// Satellites [`RtklibRelpos`] numbers: RTKLIB demo5's 204 slots (`1..=204`:
/// 32 GPS, 27 GLONASS, 36 Galileo, 10 QZSS, BeiDou 1 to 46, 14 NavIC and
/// 39 SBAS) followed by BeiDou PRNs 47 to 63 (`205..=221`, defined by
/// BDS-SIS-ICD-B1I-3.0 and BDS-SIS-ICD-B1C-1.0). Keeping `1..=204` unchanged
/// preserves every previously accepted satellite's number and relative filter
/// state ordering.
pub const RTKLIB_MAXSAT: usize = 221;

const NSATGPS: usize = 32;
const NSATGLO: usize = 27;
const NSATGAL: usize = 36;
const NSATQZS: usize = 10;
const NSATCMP_RTKLIB: usize = 46;
const NSATCMP: usize = 63;
const NSATIRN: usize = 14;
const NSATSBS: usize = 39;
const MINPRNQZS: u16 = 193;
const MINPRNSBS: u16 = 120;
const RTKLIB_BASE_MAXSAT: usize =
    NSATGPS + NSATGLO + NSATGAL + NSATQZS + NSATCMP_RTKLIB + NSATIRN + NSATSBS;

/// RTKLIB `NFREQ`.
const NFREQ: usize = 3;
/// Position states without dynamics (`NP`).
const NP: usize = 3;
/// RTKLIB `VAR_POS`: initial position variance, m².
const VAR_POS: f64 = 30.0 * 30.0;
/// RTKLIB `MAX_VAR_EPH`: ephemeris variance above which a satellite is excluded.
const MAX_VAR_EPH: f64 = 300.0 * 300.0;
/// RTKLIB `DTTOL` without `OBS_100HZ`.
const DTTOL: f64 = 0.025;
const LLI_SLIP: u8 = 0x01;
const LLI_HALFC: u8 = 0x02;
const LLI_MASK: u8 = LLI_SLIP | LLI_HALFC;
/// RTKLIB `D2R`; RTKLIB's `PI` literal is `core::f64::consts::PI`.
const D2R: f64 = core::f64::consts::PI / 180.0;

/// RTKLIB solution quality (`SOLQ_*`) reported by [`RtklibRelpos::status`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelposStatus {
    /// No solution (`SOLQ_NONE`).
    None,
    /// Integer ambiguities fixed (`SOLQ_FIX`).
    Fixed,
    /// Float ambiguities (`SOLQ_FLOAT`).
    Float,
    /// Code differential solution (`SOLQ_DGPS`), fewer than four valid phases.
    Differential,
    /// Single-point solution from the rover fix (`SOLQ_SINGLE`).
    Single,
}

impl RelposStatus {
    /// RTKLIB's `SOLQ_*` number.
    pub const fn rtklib_code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Fixed => 1,
            Self::Float => 2,
            Self::Differential => 4,
            Self::Single => 5,
        }
    }

    /// The status for RTKLIB's `SOLQ_*` number, `None` for one this filter
    /// does not produce.
    pub const fn from_rtklib_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::Fixed),
            2 => Some(Self::Float),
            4 => Some(Self::Differential),
            5 => Some(Self::Single),
            _ => None,
        }
    }
}

/// RTKLIB positioning mode (`pos1-posmode`) for [`RtklibRelpos`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelposMode {
    /// `PMODE_KINEMA`: the position restarts from the rover fix every epoch.
    Kinematic,
    /// `PMODE_STATIC`: the position starts from the first rover fix and is held.
    Static,
}

/// RTKLIB integer ambiguity resolution mode (`pos2-armode`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelposAmbiguityMode {
    /// `ARMODE_OFF`.
    Off,
    /// `ARMODE_CONT`: continuous.
    Continuous,
    /// `ARMODE_INST`: instantaneous, phase biases restart every epoch.
    ///
    /// As in RTKLIB demo5 `manage_amb_LAMBDA`, [`RelposOptions::max_position_variance_m2`]
    /// (default `0.25` m²) still gates ambiguity resolution in this mode. In
    /// kinematic mode, where both position and biases reset every epoch, the
    /// single-epoch float variance often exceeds `0.25` m²; raise
    /// `max_position_variance_m2` (up to `f64::MAX`) to resolve without that gate.
    Instantaneous,
    /// `ARMODE_FIXHOLD`: fix and hold.
    FixAndHold,
}

/// RTKLIB GLONASS integer ambiguity resolution mode (`pos2-gloarmode`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelposGlonassAmbiguityMode {
    /// GLONASS observations are used and their ambiguities stay float. RTKLIB demo5
    /// `75a2e562` resolves them in its `GLO_ARMODE_OFF` too; `On` gives its results.
    Off,
    /// `GLO_ARMODE_ON`: GLONASS ambiguities are resolved as if the receivers had no
    /// inter-channel biases. Between receivers of different makers the biases can keep
    /// all ambiguities from being fixed.
    On,
    /// `GLO_ARMODE_AUTOCAL`: GLONASS inter-channel bias states. [`RtklibRelpos`]
    /// has no such states.
    Autocal,
    /// `GLO_ARMODE_FIXHOLD`: GLONASS ambiguities enter LAMBDA only after
    /// `holdamb` has run, and `holdamb` moves GLONASS and SBAS fractional
    /// biases into inter-channel biases. [`RtklibRelpos`] computes this mode
    /// only where neither GLONASS nor SBAS is among the systems, where the mode has
    /// no effect.
    FixAndHold,
}

/// Receiver of a [`RelposObservation`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelposReceiver {
    /// RTKLIB receiver 1.
    Rover,
    /// RTKLIB receiver 2, the base station.
    Base,
}

/// RTKLIB `prcopt_t` settings that [`RtklibRelpos`] reads.
///
/// [`Default`] gives RTKLIB's `prcopt_default` values, with the base position
/// at the origin, except for two that [`RtklibRelpos`] does not compute: receiver
/// dynamics are off, and GLONASS ambiguities stay float
/// ([`RelposGlonassAmbiguityMode::Off`]), where RTKLIB has both dynamics and
/// GLONASS fix-and-hold on.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RelposOptions {
    /// `mode`.
    pub mode: RelposMode,
    /// `dynamics`: estimate receiver velocity and acceleration. Off by default;
    /// [`RtklibRelpos`] has position states only and refuses `true`.
    pub dynamics: bool,
    /// `nf`: carriers per satellite, 1 to 3.
    pub frequencies: usize,
    /// `navsys`: systems whose satellites are used.
    pub systems: Vec<GnssSystem>,
    /// `elmin`: elevation mask, radians.
    pub elevation_mask_rad: f64,
    /// `modear`.
    pub ambiguity_mode: RelposAmbiguityMode,
    /// `glomodear`.
    pub glonass_ambiguity_mode: RelposGlonassAmbiguityMode,
    /// `bdsmodear`: resolve BeiDou ambiguities.
    pub beidou_ambiguities: bool,
    /// `arfilter`: withhold newly locked satellites when the ratio drops.
    pub ambiguity_filter: bool,
    /// `maxout`: outage count after which a phase bias restarts.
    pub max_outage: u32,
    /// `minlock`: lock count before a satellite takes part in resolution.
    pub min_lock: i32,
    /// `minfixsats`: satellites needed to attempt resolution.
    pub min_fix_satellites: i32,
    /// `minholdsats`: satellites needed to hold ambiguities.
    pub min_hold_satellites: i32,
    /// `mindropsats`: satellites needed to exclude one after a failed fix.
    pub min_drop_satellites: i32,
    /// `minfix`: consecutive fixes before ambiguities are held.
    pub min_fix: i32,
    /// `eratio`: code-to-phase error ratio per carrier.
    pub code_phase_ratio: [f64; NFREQ],
    /// `err[1]`: constant phase error term, metres.
    pub phase_error_m: f64,
    /// `err[2]`: elevation-dependent phase error term, metres.
    pub phase_error_elevation_m: f64,
    /// `err[3]`: baseline-dependent phase error term, metres per 10 km.
    pub phase_error_baseline_m: f64,
    /// `sclkstab`: satellite clock stability, s/s.
    pub satellite_clock_stability: f64,
    /// `std[0]`: initial phase bias standard deviation, cycles.
    pub initial_bias_std_cycles: f64,
    /// `prn[0]`: phase bias process noise, cycles per square-root second.
    pub bias_process_noise: f64,
    /// `thresar[0]`: ratio-test threshold. As in RTKLIB, a value under 1 turns the
    /// resolution of the ambiguities off.
    pub ratio_threshold: f64,
    /// `thresar[1]`: mean position variance above which resolution is skipped, m².
    ///
    /// RTKLIB demo5 applies this gate in [`RelposAmbiguityMode::Instantaneous`]
    /// as well as continuous and fix-and-hold modes. Setting a larger finite
    /// ceiling (up to `f64::MAX`) bypasses the gate for any finite float
    /// position variance.
    pub max_position_variance_m2: f64,
    /// `thresar[5]`: lowest ratio threshold of the satellite-count adjustment.
    pub min_ratio_threshold: f64,
    /// `thresar[6]`: highest ratio threshold of the satellite-count adjustment.
    pub max_ratio_threshold: f64,
    /// `elmaskar`: elevation mask for resolution, radians.
    pub ambiguity_elevation_mask_rad: f64,
    /// `elmaskhold`: elevation mask for holding, radians.
    pub hold_elevation_mask_rad: f64,
    /// `thresslip`: geometry-free phase jump that flags a slip, metres (0 disables).
    pub slip_threshold_m: f64,
    /// `varholdamb`: variance of the hold pseudo-measurements, cycles².
    pub hold_variance_cycles2: f64,
    /// `maxtdiff`: largest rover-base time difference, seconds.
    pub max_age_s: f64,
    /// `maxinno`: innovation rejection thresholds for phase and code, metres.
    pub max_innovation_m: [f64; 2],
    /// `niter`: filter iterations per epoch.
    pub iterations: usize,
    /// `rb`: base station ECEF position, metres.
    pub base_ecef_m: [f64; 3],
    /// `tidecorr` bit 1: displace each receiver by the solid Earth tide
    /// (`tidedisp` without Earth orientation parameters).
    pub solid_earth_tide: bool,
    /// Apply the Saastamoinen zenith hydrostatic delay mapped by Niell.
    /// Defaults to `true`, as RTKLIB `zdres` does even under `TROPOPT_OFF`.
    pub hydrostatic_troposphere: bool,
    /// `pcvr[r].off`: receiver antenna phase-centre offset per carrier slot,
    /// rover then base, east, north and up metres.
    pub antenna_offset_enu_m: [[[f64; 3]; NFREQ]; 2],
    /// `antdel`: antenna delta, rover then base, east, north and up metres.
    pub antenna_delta_enu_m: [[f64; 3]; 2],
}

impl Default for RelposOptions {
    fn default() -> Self {
        Self {
            mode: RelposMode::Kinematic,
            dynamics: false,
            frequencies: 2,
            systems: vec![GnssSystem::Gps, GnssSystem::Glonass, GnssSystem::Galileo],
            elevation_mask_rad: 15.0 * D2R,
            ambiguity_mode: RelposAmbiguityMode::FixAndHold,
            glonass_ambiguity_mode: RelposGlonassAmbiguityMode::Off,
            beidou_ambiguities: false,
            ambiguity_filter: true,
            max_outage: 20,
            min_lock: 0,
            min_fix_satellites: 4,
            min_hold_satellites: 5,
            min_drop_satellites: 10,
            min_fix: 20,
            code_phase_ratio: [300.0; NFREQ],
            phase_error_m: 0.003,
            phase_error_elevation_m: 0.003,
            phase_error_baseline_m: 0.0,
            satellite_clock_stability: 5e-12,
            initial_bias_std_cycles: 30.0,
            bias_process_noise: 1e-4,
            ratio_threshold: 3.0,
            max_position_variance_m2: 0.25,
            min_ratio_threshold: 3.0,
            max_ratio_threshold: 3.0,
            ambiguity_elevation_mask_rad: 0.0,
            hold_elevation_mask_rad: 0.0,
            slip_threshold_m: 0.05,
            hold_variance_cycles2: 0.1,
            max_age_s: 30.0,
            max_innovation_m: [5.0, 30.0],
            iterations: 1,
            base_ecef_m: [0.0; 3],
            solid_earth_tide: false,
            hydrostatic_troposphere: true,
            antenna_offset_enu_m: [[[0.0; 3]; NFREQ]; 2],
            antenna_delta_enu_m: [[0.0; 3]; 2],
        }
    }
}

impl RelposOptions {
    /// Set [`Self::mode`].
    #[must_use]
    pub fn with_mode(mut self, mode: RelposMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set [`Self::dynamics`].
    #[must_use]
    pub fn with_dynamics(mut self, dynamics: bool) -> Self {
        self.dynamics = dynamics;
        self
    }

    /// Set [`Self::frequencies`].
    #[must_use]
    pub fn with_frequencies(mut self, frequencies: usize) -> Self {
        self.frequencies = frequencies;
        self
    }

    /// Set [`Self::systems`].
    #[must_use]
    pub fn with_systems(mut self, systems: Vec<GnssSystem>) -> Self {
        self.systems = systems;
        self
    }

    /// Set [`Self::elevation_mask_rad`].
    #[must_use]
    pub fn with_elevation_mask_rad(mut self, elevation_mask_rad: f64) -> Self {
        self.elevation_mask_rad = elevation_mask_rad;
        self
    }

    /// Set [`Self::ambiguity_mode`].
    #[must_use]
    pub fn with_ambiguity_mode(mut self, ambiguity_mode: RelposAmbiguityMode) -> Self {
        self.ambiguity_mode = ambiguity_mode;
        self
    }

    /// Set [`Self::glonass_ambiguity_mode`].
    #[must_use]
    pub fn with_glonass_ambiguity_mode(
        mut self,
        glonass_ambiguity_mode: RelposGlonassAmbiguityMode,
    ) -> Self {
        self.glonass_ambiguity_mode = glonass_ambiguity_mode;
        self
    }

    /// Set [`Self::beidou_ambiguities`].
    #[must_use]
    pub fn with_beidou_ambiguities(mut self, beidou_ambiguities: bool) -> Self {
        self.beidou_ambiguities = beidou_ambiguities;
        self
    }

    /// Set [`Self::ambiguity_filter`].
    #[must_use]
    pub fn with_ambiguity_filter(mut self, ambiguity_filter: bool) -> Self {
        self.ambiguity_filter = ambiguity_filter;
        self
    }

    /// Set [`Self::max_outage`].
    #[must_use]
    pub fn with_max_outage(mut self, max_outage: u32) -> Self {
        self.max_outage = max_outage;
        self
    }

    /// Set [`Self::min_lock`].
    #[must_use]
    pub fn with_min_lock(mut self, min_lock: i32) -> Self {
        self.min_lock = min_lock;
        self
    }

    /// Set [`Self::min_fix_satellites`].
    #[must_use]
    pub fn with_min_fix_satellites(mut self, min_fix_satellites: i32) -> Self {
        self.min_fix_satellites = min_fix_satellites;
        self
    }

    /// Set [`Self::min_hold_satellites`].
    #[must_use]
    pub fn with_min_hold_satellites(mut self, min_hold_satellites: i32) -> Self {
        self.min_hold_satellites = min_hold_satellites;
        self
    }

    /// Set [`Self::min_drop_satellites`].
    #[must_use]
    pub fn with_min_drop_satellites(mut self, min_drop_satellites: i32) -> Self {
        self.min_drop_satellites = min_drop_satellites;
        self
    }

    /// Set [`Self::min_fix`].
    #[must_use]
    pub fn with_min_fix(mut self, min_fix: i32) -> Self {
        self.min_fix = min_fix;
        self
    }

    /// Set [`Self::code_phase_ratio`].
    #[must_use]
    pub fn with_code_phase_ratio(mut self, code_phase_ratio: [f64; NFREQ]) -> Self {
        self.code_phase_ratio = code_phase_ratio;
        self
    }

    /// Set [`Self::phase_error_m`].
    #[must_use]
    pub fn with_phase_error_m(mut self, phase_error_m: f64) -> Self {
        self.phase_error_m = phase_error_m;
        self
    }

    /// Set [`Self::phase_error_elevation_m`].
    #[must_use]
    pub fn with_phase_error_elevation_m(mut self, phase_error_elevation_m: f64) -> Self {
        self.phase_error_elevation_m = phase_error_elevation_m;
        self
    }

    /// Set [`Self::phase_error_baseline_m`].
    #[must_use]
    pub fn with_phase_error_baseline_m(mut self, phase_error_baseline_m: f64) -> Self {
        self.phase_error_baseline_m = phase_error_baseline_m;
        self
    }

    /// Set [`Self::satellite_clock_stability`].
    #[must_use]
    pub fn with_satellite_clock_stability(mut self, satellite_clock_stability: f64) -> Self {
        self.satellite_clock_stability = satellite_clock_stability;
        self
    }

    /// Set [`Self::initial_bias_std_cycles`].
    #[must_use]
    pub fn with_initial_bias_std_cycles(mut self, initial_bias_std_cycles: f64) -> Self {
        self.initial_bias_std_cycles = initial_bias_std_cycles;
        self
    }

    /// Set [`Self::bias_process_noise`].
    #[must_use]
    pub fn with_bias_process_noise(mut self, bias_process_noise: f64) -> Self {
        self.bias_process_noise = bias_process_noise;
        self
    }

    /// Set [`Self::ratio_threshold`].
    #[must_use]
    pub fn with_ratio_threshold(mut self, ratio_threshold: f64) -> Self {
        self.ratio_threshold = ratio_threshold;
        self
    }

    /// Set [`Self::max_position_variance_m2`].
    #[must_use]
    pub fn with_max_position_variance_m2(mut self, max_position_variance_m2: f64) -> Self {
        self.max_position_variance_m2 = max_position_variance_m2;
        self
    }

    /// Set [`Self::min_ratio_threshold`].
    #[must_use]
    pub fn with_min_ratio_threshold(mut self, min_ratio_threshold: f64) -> Self {
        self.min_ratio_threshold = min_ratio_threshold;
        self
    }

    /// Set [`Self::max_ratio_threshold`].
    #[must_use]
    pub fn with_max_ratio_threshold(mut self, max_ratio_threshold: f64) -> Self {
        self.max_ratio_threshold = max_ratio_threshold;
        self
    }

    /// Set [`Self::ambiguity_elevation_mask_rad`].
    #[must_use]
    pub fn with_ambiguity_elevation_mask_rad(mut self, ambiguity_elevation_mask_rad: f64) -> Self {
        self.ambiguity_elevation_mask_rad = ambiguity_elevation_mask_rad;
        self
    }

    /// Set [`Self::hold_elevation_mask_rad`].
    #[must_use]
    pub fn with_hold_elevation_mask_rad(mut self, hold_elevation_mask_rad: f64) -> Self {
        self.hold_elevation_mask_rad = hold_elevation_mask_rad;
        self
    }

    /// Set [`Self::slip_threshold_m`].
    #[must_use]
    pub fn with_slip_threshold_m(mut self, slip_threshold_m: f64) -> Self {
        self.slip_threshold_m = slip_threshold_m;
        self
    }

    /// Set [`Self::hold_variance_cycles2`].
    #[must_use]
    pub fn with_hold_variance_cycles2(mut self, hold_variance_cycles2: f64) -> Self {
        self.hold_variance_cycles2 = hold_variance_cycles2;
        self
    }

    /// Set [`Self::max_age_s`].
    #[must_use]
    pub fn with_max_age_s(mut self, max_age_s: f64) -> Self {
        self.max_age_s = max_age_s;
        self
    }

    /// Set [`Self::max_innovation_m`].
    #[must_use]
    pub fn with_max_innovation_m(mut self, max_innovation_m: [f64; 2]) -> Self {
        self.max_innovation_m = max_innovation_m;
        self
    }

    /// Set [`Self::iterations`].
    #[must_use]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set [`Self::base_ecef_m`].
    #[must_use]
    pub fn with_base_ecef_m(mut self, base_ecef_m: [f64; 3]) -> Self {
        self.base_ecef_m = base_ecef_m;
        self
    }

    /// Set [`Self::solid_earth_tide`].
    #[must_use]
    pub fn with_solid_earth_tide(mut self, solid_earth_tide: bool) -> Self {
        self.solid_earth_tide = solid_earth_tide;
        self
    }

    /// Set [`Self::hydrostatic_troposphere`].
    #[must_use]
    pub fn with_hydrostatic_troposphere(mut self, hydrostatic_troposphere: bool) -> Self {
        self.hydrostatic_troposphere = hydrostatic_troposphere;
        self
    }

    /// Set [`Self::antenna_offset_enu_m`].
    #[must_use]
    pub fn with_antenna_offset_enu_m(
        mut self,
        antenna_offset_enu_m: [[[f64; 3]; NFREQ]; 2],
    ) -> Self {
        self.antenna_offset_enu_m = antenna_offset_enu_m;
        self
    }

    /// Set [`Self::antenna_delta_enu_m`].
    #[must_use]
    pub fn with_antenna_delta_enu_m(mut self, antenna_delta_enu_m: [[f64; 3]; 2]) -> Self {
        self.antenna_delta_enu_m = antenna_delta_enu_m;
        self
    }
}

/// One satellite's observation at one receiver, as RTKLIB's `obsd_t`, with the
/// `satposs` state RTKLIB computes for it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RelposObservation {
    /// Constellation.
    pub system: GnssSystem,
    /// PRN or slot number as RTKLIB numbers it (QZSS from 193, SBAS from 120).
    pub prn: u16,
    /// Receiver.
    pub receiver: RelposReceiver,
    /// Receiver sampling time, GPST.
    pub time: RtklibEpoch,
    /// Observation code per carrier (`code`); 0 marks none. A change flags a slip.
    pub codes: [u8; NFREQ],
    /// Loss-of-lock indicator per carrier (`LLI`).
    ///
    /// Only bits 0 (`0x01`, cycle slip) and 1 (`0x02`, half-cycle ambiguity)
    /// are read; upper bits are masked on input, matching RTKLIB's RINEX and
    /// RTCM readers and preventing upper-bit flags (such as `0x40`/`0x80` or
    /// RINEX bit 2) from spilling into the filter's stored previous-LLI slots.
    pub lli: [u8; NFREQ],
    /// Carrier frequency per carrier, Hz (`sat2freq`); 0 where unknown.
    pub frequency_hz: [f64; NFREQ],
    /// Carrier phase per carrier, cycles; 0 where absent.
    pub carrier_phase_cycles: [f64; NFREQ],
    /// Pseudorange per carrier, metres; 0 where absent.
    pub pseudorange_m: [f64; NFREQ],
    /// Satellite ECEF position at transmission, metres (`satposs` `rs`).
    pub satellite_position_m: [f64; 3],
    /// Satellite clock bias, seconds (`satposs` `dts`).
    pub satellite_clock_s: f64,
    /// Ephemeris variance, m² (`satposs` `var`).
    pub ephemeris_variance_m2: f64,
    /// Satellite health (`satposs` `svh`); negative where no ephemeris exists.
    pub satellite_health: i32,
}

impl RelposObservation {
    /// An observation with no carriers and no satellite state.
    pub fn new(system: GnssSystem, prn: u16, receiver: RelposReceiver, time: RtklibEpoch) -> Self {
        Self {
            system,
            prn,
            receiver,
            time,
            codes: [0; NFREQ],
            lli: [0; NFREQ],
            frequency_hz: [0.0; NFREQ],
            carrier_phase_cycles: [0.0; NFREQ],
            pseudorange_m: [0.0; NFREQ],
            satellite_position_m: [0.0; 3],
            satellite_clock_s: 0.0,
            ephemeris_variance_m2: 0.0,
            satellite_health: -1,
        }
    }
}

/// The rover single-point solution RTKLIB `pntpos` leaves in `sol_t` and
/// `ssat_t` before `relpos` runs.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RelposRoverFix {
    /// Whether `pntpos` returned a solution.
    pub solved: bool,
    /// `sol.time`: the receiver-clock-corrected epoch, GPST.
    pub time: RtklibEpoch,
    /// `sol.rr`: rover ECEF position, metres.
    pub ecef_m: [f64; 3],
    /// `sol.stat`.
    pub status: RelposStatus,
    /// `sol.ns`. [`RtklibRelpos::satellites`] reports this count after every
    /// update in which `relpos` does not store a filter update.
    pub satellites: u8,
    /// `sol.ratio`.
    pub ratio: f32,
    /// `ssat.azel` per rover observation in observation order, radians.
    pub azimuth_elevation_rad: Vec<[f64; 2]>,
}

impl RelposRoverFix {
    /// A rover solution with no satellite angles, a zero ratio and no satellite
    /// count, reported as single when `solved`.
    pub fn new(solved: bool, time: RtklibEpoch, ecef_m: [f64; 3]) -> Self {
        Self {
            solved,
            time,
            ecef_m,
            status: if solved {
                RelposStatus::Single
            } else {
                RelposStatus::None
            },
            satellites: 0,
            ratio: 0.0,
            azimuth_elevation_rad: Vec::new(),
        }
    }
}

/// One `rtkpos` call: rover observations then base observations, each sorted
/// by RTKLIB satellite number, and the rover single-point solution.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RelposEpoch {
    /// Observations, rover first, each receiver sorted by satellite number.
    pub observations: Vec<RelposObservation>,
    /// The rover single-point solution.
    pub rover_fix: RelposRoverFix,
}

impl RelposEpoch {
    /// An epoch from its observations and rover solution.
    pub fn new(observations: Vec<RelposObservation>, rover_fix: RelposRoverFix) -> Self {
        Self {
            observations,
            rover_fix,
        }
    }
}

/// Input that [`RtklibRelpos`] cannot process.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RelposError {
    /// The options have a carrier count outside 1 to 3, no filter iteration or
    /// a non-finite value, or ask for a setting this filter does not compute:
    /// receiver dynamics, GLONASS inter-channel bias calibration, or GLONASS
    /// fix-and-hold with GLONASS or SBAS among the systems.
    #[error("relpos options out of range: {0}")]
    InvalidOptions(&'static str),
    /// An observation names a satellite RTKLIB does not number.
    #[error("satellite {system:?} {prn} has no RTKLIB satellite number")]
    UnknownSatellite {
        /// Constellation.
        system: GnssSystem,
        /// PRN.
        prn: u16,
    },
    /// The observations are not rover then base, each sorted by satellite.
    #[error("observations are not rover then base, sorted by satellite")]
    ObservationOrder,
    /// The rover solution does not have one angle pair per rover observation.
    #[error("rover fix has {found} angle pairs for {expected} rover observations")]
    RoverAngles {
        /// Rover observations.
        expected: usize,
        /// Angle pairs supplied.
        found: usize,
    },
    /// An observation has a non-finite frequency, carrier phase or pseudorange
    /// on one of the configured carriers, or a non-finite satellite position,
    /// clock or ephemeris variance.
    #[error("{receiver:?} observation of {system:?} {prn} has a non-finite value")]
    NonFiniteObservation {
        /// Constellation.
        system: GnssSystem,
        /// PRN.
        prn: u16,
        /// Receiver.
        receiver: RelposReceiver,
    },
    /// The rover fix has a non-finite position, ratio or satellite angle.
    #[error("rover fix has a non-finite value")]
    NonFiniteRoverFix,
    /// RTKLIB's arithmetic on the epoch's finite inputs reached a non-finite
    /// state, covariance, fixed solution, ratio or geometry-free phase. The
    /// filter keeps its state from before the epoch.
    #[error("relpos update reached a non-finite filter value")]
    NonFiniteState,
}

#[derive(Debug, Clone, Default)]
struct SatStatus {
    sys: Option<GnssSystem>,
    azel: [f64; 2],
    vsat: [bool; NFREQ],
    fix: [u8; NFREQ],
    slip: [u8; NFREQ],
    lock: [i32; NFREQ],
    outc: [u32; NFREQ],
    rejc: [i32; NFREQ],
    gf: [f64; NFREQ - 1],
    code: [[u8; 2]; NFREQ],
    pt: [[Option<RtklibEpoch>; NFREQ]; 2],
}

#[derive(Debug, Clone)]
struct Solution {
    time: Option<RtklibEpoch>,
    rr: [f64; 3],
    status: RelposStatus,
    ns: u8,
    age: f32,
    ratio: f32,
    thres: f32,
    prev_ratio1: f32,
    prev_ratio2: f32,
}

/// RTKLIB `rtk_t` for static and kinematic relative positioning.
#[derive(Debug, Clone)]
pub struct RtklibRelpos {
    opt: RelposOptions,
    nx: usize,
    na: usize,
    x: Vec<f64>,
    p: Vec<f64>,
    xa: Vec<f64>,
    pa: Vec<f64>,
    sol: Solution,
    rb: [f64; 3],
    tt: f64,
    nfix: i32,
    nb_ar: i32,
    excsat: usize,
    holdamb: bool,
    epoch: u64,
    ssat: Vec<SatStatus>,
}

/// Per-epoch working arrays of `relpos`, indexed by observation.
struct Work<'a> {
    obs: &'a [Obs],
    nf: usize,
    y: Vec<f64>,
    e: Vec<f64>,
    azel: Vec<f64>,
    freq: Vec<f64>,
}

/// An observation with its RTKLIB satellite number.
#[derive(Debug, Clone)]
struct Obs {
    sat: usize,
    rcv: usize,
    sys: GnssSystem,
    time: RtklibEpoch,
    code: [u8; NFREQ],
    lli: [u8; NFREQ],
    freq: [f64; NFREQ],
    l: [f64; NFREQ],
    p: [f64; NFREQ],
    rs: [f64; 3],
    dts: f64,
    var: f64,
    svh: i32,
}

/// Satellite number (`satno`) of a system and PRN.
///
/// Numbers `1..=204` match RTKLIB demo5 `75a2e562` (GPS 1–32, GLONASS 1–27,
/// Galileo 1–36, QZSS 193–202, BeiDou 1–46, NavIC 1–14, SBAS 120–158). BeiDou
/// PRNs 47–63 (defined by BDS-SIS-ICD-B1I-3.0 and BDS-SIS-ICD-B1C-1.0, beyond
/// RTKLIB demo5's `MAXPRNCMP = 46`) occupy `205..=221` so every satellite
/// accepted by RTKLIB demo5 keeps its number and relative filter state order.
pub fn rtklib_satellite_number(system: GnssSystem, prn: u16) -> Option<usize> {
    let prn = usize::from(prn);
    if system == GnssSystem::BeiDou && (NSATCMP_RTKLIB + 1..=NSATCMP).contains(&prn) {
        return Some(RTKLIB_BASE_MAXSAT + prn - NSATCMP_RTKLIB);
    }
    let (offset, first, count) = match system {
        GnssSystem::Gps => (0, 1, NSATGPS),
        GnssSystem::Glonass => (NSATGPS, 1, NSATGLO),
        GnssSystem::Galileo => (NSATGPS + NSATGLO, 1, NSATGAL),
        GnssSystem::Qzss => (NSATGPS + NSATGLO + NSATGAL, usize::from(MINPRNQZS), NSATQZS),
        GnssSystem::BeiDou => (NSATGPS + NSATGLO + NSATGAL + NSATQZS, 1, NSATCMP_RTKLIB),
        GnssSystem::Navic => (
            NSATGPS + NSATGLO + NSATGAL + NSATQZS + NSATCMP_RTKLIB,
            1,
            NSATIRN,
        ),
        GnssSystem::Sbas => (
            NSATGPS + NSATGLO + NSATGAL + NSATQZS + NSATCMP_RTKLIB + NSATIRN,
            usize::from(MINPRNSBS),
            NSATSBS,
        ),
    };
    (first..first + count)
        .contains(&prn)
        .then(|| offset + prn - first + 1)
}

/// System and PRN of a satellite number (`satsys`).
pub fn rtklib_satellite_system(sat: usize) -> Option<(GnssSystem, u16)> {
    let table = [
        (GnssSystem::Gps, 1, NSATGPS),
        (GnssSystem::Glonass, 1, NSATGLO),
        (GnssSystem::Galileo, 1, NSATGAL),
        (GnssSystem::Qzss, usize::from(MINPRNQZS), NSATQZS),
        (GnssSystem::BeiDou, 1, NSATCMP_RTKLIB),
        (GnssSystem::Navic, 1, NSATIRN),
        (GnssSystem::Sbas, usize::from(MINPRNSBS), NSATSBS),
        (
            GnssSystem::BeiDou,
            NSATCMP_RTKLIB + 1,
            NSATCMP - NSATCMP_RTKLIB,
        ),
    ];
    if sat == 0 {
        return None;
    }
    let mut rest = sat - 1;
    for (system, first, count) in table {
        if rest < count {
            return Some((system, u16::try_from(first + rest).ok()?));
        }
        rest -= count;
    }
    None
}

fn sys_of(sat: usize) -> Option<GnssSystem> {
    rtklib_satellite_system(sat).map(|(system, _)| system)
}

/// RTKLIB `test_sys`: m = 0 GPS/SBAS, 1 GLONASS, 2 Galileo, 3 BeiDou, 4 QZSS, 5 NavIC.
fn test_sys(sys: Option<GnssSystem>, m: usize) -> bool {
    match sys {
        Some(GnssSystem::Gps | GnssSystem::Sbas) => m == 0,
        Some(GnssSystem::Glonass) => m == 1,
        Some(GnssSystem::Galileo) => m == 2,
        Some(GnssSystem::BeiDou) => m == 3,
        Some(GnssSystem::Qzss) => m == 4,
        Some(GnssSystem::Navic) => m == 5,
        None => false,
    }
}

/// RTKLIB `dot`: the products summed from the last element to the first.
///
/// Kept local: `vec3::dot3_ref` sums from the first element, so the two
/// round differently.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut c = 0.0;
    for (x, y) in a.iter().zip(b).rev() {
        c += x * y;
    }
    c
}

/// RTKLIB `norm`: the square root of the reverse-order `dot` above, kept local
/// for the same reason.
fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// RTKLIB `matmul` without BLAS: `C = op(A) op(B)`, `C` `n` x `k`, inner size `m`,
/// column-major, each element summed from zero in inner-index order. `sign`
/// selects `matmul` (`None`), `matmulp` (`+`) or `matmulm` (`-`).
#[allow(clippy::too_many_arguments)]
fn matmul(
    tr: [bool; 2],
    n: usize,
    k: usize,
    m: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    accumulate: Option<bool>,
) {
    for j in 0..k {
        for i in 0..n {
            let mut d = 0.0;
            for x in 0..m {
                let av = if tr[0] { a[x + i * m] } else { a[i + x * n] };
                let bv = if tr[1] { b[j + x * k] } else { b[x + j * m] };
                d += av * bv;
            }
            let slot = &mut c[i + j * n];
            match accumulate {
                None => *slot = d,
                Some(true) => *slot += d,
                Some(false) => *slot -= d,
            }
        }
    }
}

/// RTKLIB `ludcmp`: Crout LU with implicit row scaling, column-major.
fn ludcmp(a: &mut [f64], n: usize, indx: &mut [usize]) -> bool {
    let mut vv = vec![0.0; n];
    for (i, slot) in vv.iter_mut().enumerate() {
        let mut big = 0.0;
        for j in 0..n {
            let tmp = a[i + j * n].abs();
            if tmp > big {
                big = tmp;
            }
        }
        if big > 0.0 {
            *slot = 1.0 / big;
        } else {
            return false;
        }
    }
    let mut imax = 0;
    for j in 0..n {
        for i in 0..j {
            let mut s = a[i + j * n];
            for k in 0..i {
                s -= a[i + k * n] * a[k + j * n];
            }
            a[i + j * n] = s;
        }
        let mut big = 0.0;
        for i in j..n {
            let mut s = a[i + j * n];
            for k in 0..j {
                s -= a[i + k * n] * a[k + j * n];
            }
            a[i + j * n] = s;
            let tmp = vv[i] * s.abs();
            if tmp >= big {
                big = tmp;
                imax = i;
            }
        }
        if j != imax {
            for k in 0..n {
                a.swap(imax + k * n, j + k * n);
            }
            vv[imax] = vv[j];
        }
        indx[j] = imax;
        if a[j + j * n] == 0.0 {
            return false;
        }
        if j != n - 1 {
            let tmp = 1.0 / a[j + j * n];
            for i in j + 1..n {
                a[i + j * n] *= tmp;
            }
        }
    }
    true
}

/// RTKLIB `lubksb`.
fn lubksb(a: &[f64], n: usize, indx: &[usize], b: &mut [f64]) {
    let mut ii: Option<usize> = None;
    for i in 0..n {
        let ip = indx[i];
        let mut s = b[ip];
        b[ip] = b[i];
        if let Some(start) = ii {
            for j in start..i {
                s -= a[i + j * n] * b[j];
            }
        } else if s != 0.0 {
            ii = Some(i);
        }
        b[i] = s;
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in i + 1..n {
            s -= a[i + j * n] * b[j];
        }
        b[i] = s / a[i + i * n];
    }
}

/// RTKLIB `matinv` in place; `false` where `ludcmp` fails.
fn matinv(a: &mut [f64], n: usize) -> bool {
    let mut lu = a[..n * n].to_vec();
    let mut indx = vec![0; n];
    if !ludcmp(&mut lu, n, &mut indx) {
        return false;
    }
    for j in 0..n {
        let column = &mut a[j * n..(j + 1) * n];
        column.fill(0.0);
        column[j] = 1.0;
        lubksb(&lu, n, &indx, column);
    }
    true
}

/// RTKLIB `filter_`: `K = P H (H' P H + R)^-1`, `xp = x + K v`, `Pp = (I - K H') P`.
fn filter_core(
    x: &[f64],
    p: &[f64],
    h: &[f64],
    v: &[f64],
    r: &[f64],
    n: usize,
    m: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut f = vec![0.0; n * m];
    let mut q = r[..m * m].to_vec();
    let mut xp = x.to_vec();
    matmul([false, false], n, m, n, p, h, &mut f, None);
    matmul([true, false], m, m, n, h, &f, &mut q, Some(true));
    if !matinv(&mut q, m) {
        return None;
    }
    let mut k = vec![0.0; n * m];
    matmul([false, false], n, m, m, &f, &q, &mut k, None);
    matmul([false, false], n, 1, m, &k, v, &mut xp, Some(true));
    let mut ident = vec![0.0; n * n];
    for i in 0..n {
        ident[i + i * n] = 1.0;
    }
    matmul([false, true], n, n, m, &k, h, &mut ident, Some(false));
    let mut pp = vec![0.0; n * n];
    matmul([false, false], n, n, n, &ident, p, &mut pp, None);
    Some((xp, pp))
}

/// RTKLIB `filter` over the states with a nonzero value and positive variance.
/// `false` where the innovation covariance is singular, leaving `x` and `P`
/// unchanged (RTKLIB then copies an unset covariance back).
fn filter(
    x: &mut [f64],
    p: &mut [f64],
    h: &[f64],
    v: &[f64],
    r: &[f64],
    n: usize,
    m: usize,
) -> bool {
    let ix: Vec<usize> = (0..n)
        .filter(|&i| x[i] != 0.0 && p[i + i * n] > 0.0)
        .collect();
    let k = ix.len();
    let mut x_ = vec![0.0; k];
    let mut p_ = vec![0.0; k * k];
    let mut h_ = vec![0.0; k * m];
    for i in 0..k {
        x_[i] = x[ix[i]];
        for j in 0..k {
            p_[i + j * k] = p[ix[i] + ix[j] * n];
        }
        for j in 0..m {
            h_[i + j * k] = h[ix[i] + j * n];
        }
    }
    let Some((xp, pp)) = filter_core(&x_, &p_, &h_, v, r, k, m) else {
        return false;
    };
    for i in 0..k {
        x[ix[i]] = xp[i];
        for j in 0..k {
            p[ix[i] + ix[j] * n] = pp[i + j * k];
        }
    }
    true
}

/// Refuses options this filter does not compute or that are not finite.
fn check_options(o: &RelposOptions) -> Result<(), RelposError> {
    if o.min_lock == i32::MIN {
        return Err(RelposError::InvalidOptions("min_lock cannot be negated"));
    }
    if !(1..=NFREQ).contains(&o.frequencies) {
        return Err(RelposError::InvalidOptions("frequencies must be 1 to 3"));
    }
    if o.iterations == 0 {
        return Err(RelposError::InvalidOptions("iterations must be positive"));
    }
    if o.dynamics {
        return Err(RelposError::InvalidOptions(
            "receiver dynamics are not supported",
        ));
    }
    match o.glonass_ambiguity_mode {
        RelposGlonassAmbiguityMode::Autocal => {
            return Err(RelposError::InvalidOptions(
                "GLONASS inter-channel bias calibration is not supported",
            ));
        }
        RelposGlonassAmbiguityMode::FixAndHold
            if o.systems
                .iter()
                .any(|s| matches!(s, GnssSystem::Glonass | GnssSystem::Sbas)) =>
        {
            return Err(RelposError::InvalidOptions(
                "GLONASS fix-and-hold with GLONASS or SBAS is not supported",
            ));
        }
        _ => {}
    }
    let scalars = [
        ("elevation_mask_rad is not finite", o.elevation_mask_rad),
        ("phase_error_m is not finite", o.phase_error_m),
        (
            "phase_error_elevation_m is not finite",
            o.phase_error_elevation_m,
        ),
        (
            "phase_error_baseline_m is not finite",
            o.phase_error_baseline_m,
        ),
        (
            "satellite_clock_stability is not finite",
            o.satellite_clock_stability,
        ),
        (
            "initial_bias_std_cycles is not finite",
            o.initial_bias_std_cycles,
        ),
        ("bias_process_noise is not finite", o.bias_process_noise),
        ("ratio_threshold is not finite", o.ratio_threshold),
        (
            "max_position_variance_m2 is not finite",
            o.max_position_variance_m2,
        ),
        ("min_ratio_threshold is not finite", o.min_ratio_threshold),
        ("max_ratio_threshold is not finite", o.max_ratio_threshold),
        (
            "ambiguity_elevation_mask_rad is not finite",
            o.ambiguity_elevation_mask_rad,
        ),
        (
            "hold_elevation_mask_rad is not finite",
            o.hold_elevation_mask_rad,
        ),
        ("slip_threshold_m is not finite", o.slip_threshold_m),
        (
            "hold_variance_cycles2 is not finite",
            o.hold_variance_cycles2,
        ),
        ("max_age_s is not finite", o.max_age_s),
    ];
    for (message, value) in scalars {
        if !value.is_finite() {
            return Err(RelposError::InvalidOptions(message));
        }
    }
    let arrays: [(&'static str, &[f64]); 4] = [
        ("code_phase_ratio is not finite", &o.code_phase_ratio),
        ("max_innovation_m is not finite", &o.max_innovation_m),
        ("base_ecef_m is not finite", &o.base_ecef_m),
        (
            "antenna_delta_enu_m is not finite",
            o.antenna_delta_enu_m.as_flattened(),
        ),
    ];
    for (message, values) in arrays {
        if !values.iter().all(|v| v.is_finite()) {
            return Err(RelposError::InvalidOptions(message));
        }
    }
    if !o
        .antenna_offset_enu_m
        .as_flattened()
        .as_flattened()
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(RelposError::InvalidOptions(
            "antenna_offset_enu_m is not finite",
        ));
    }
    Ok(())
}

impl RtklibRelpos {
    /// RTKLIB `rtkinit` for these options.
    ///
    /// # Errors
    ///
    /// [`RelposError::InvalidOptions`] for options this filter does not compute
    /// (receiver dynamics, GLONASS inter-channel bias calibration, GLONASS
    /// fix-and-hold with GLONASS or SBAS among the systems), a carrier count
    /// outside 1 to 3, no filter iteration, a minimum signed lock count,
    /// or a non-finite value.
    pub fn new(options: RelposOptions) -> Result<Self, RelposError> {
        check_options(&options)?;
        let na = NP;
        let nx = na + RTKLIB_MAXSAT * options.frequencies;
        let thres = options.ratio_threshold as f32;
        let ssat = vec![SatStatus::default(); RTKLIB_MAXSAT];
        Ok(Self {
            opt: options,
            nx,
            na,
            x: vec![0.0; nx],
            p: vec![0.0; nx * nx],
            xa: vec![0.0; na],
            pa: vec![0.0; na * na],
            sol: Solution {
                time: None,
                rr: [0.0; 3],
                status: RelposStatus::None,
                ns: 0,
                age: 0.0,
                ratio: 0.0,
                thres,
                prev_ratio1: 0.0,
                prev_ratio2: 0.0,
            },
            rb: [0.0; 3],
            tt: 0.0,
            nfix: 0,
            nb_ar: 0,
            excsat: 0,
            holdamb: false,
            epoch: 0,
            ssat,
        })
    }

    /// Float state (`x`): position, then the phase bias of RTKLIB satellite
    /// `s` on carrier `f` at index `3 + RTKLIB_MAXSAT * f + s - 1`, cycles.
    pub fn state(&self) -> &[f64] {
        &self.x
    }

    /// Float state covariance (`P`), column-major, `state().len()` square.
    pub fn covariance(&self) -> &[f64] {
        &self.p
    }

    /// Fixed position state (`xa`).
    pub fn fixed_state(&self) -> &[f64] {
        &self.xa
    }

    /// Fixed position covariance (`Pa`), column-major.
    pub fn fixed_covariance(&self) -> &[f64] {
        &self.pa
    }

    /// `sol.rr`: the reported rover ECEF position, metres.
    pub fn position_ecef_m(&self) -> [f64; 3] {
        self.sol.rr
    }

    /// `sol.stat`.
    pub fn status(&self) -> RelposStatus {
        self.sol.status
    }

    /// `sol.ns`, the satellite count after the last [`Self::update`].
    ///
    /// It is recomputed only where `relpos` stores a filter update: it is then
    /// the number of common satellites with a valid first-carrier phase in that
    /// update. Every other update leaves the rover fix's
    /// [`RelposRoverFix::satellites`]. This includes a failed rover fix, an
    /// epoch without base observations, and a `relpos` run that stops before
    /// storing its update or whose filter update fails. The count then need not
    /// match [`Self::valid_satellite`].
    pub fn satellites(&self) -> u8 {
        self.sol.ns
    }

    /// `sol.ratio`: the ambiguity ratio-test value.
    pub fn ratio(&self) -> f32 {
        self.sol.ratio
    }

    /// `nfix`: consecutive fixed epochs.
    pub fn fix_count(&self) -> i32 {
        self.nfix
    }

    /// `ssat.vsat`: whether RTKLIB satellite `sat` had a valid double-difference
    /// phase on carrier `frequency` in the last `relpos` run.
    ///
    /// `relpos` clears every flag when it starts and sets those of the phase
    /// double differences it forms. An update that does not run `relpos`
    /// keeps the flags of the previous run: the rover fix failed or the epoch
    /// has no base observations. A run that stops before forming double
    /// differences leaves every flag clear. Examples include base observations
    /// older than [`RelposOptions::max_age_s`] and no common satellite above
    /// the mask. A run that stops after forming them keeps the flags of its
    /// last residual pass. [`Self::relative_epochs`] counts the runs.
    pub fn valid_satellite(&self, sat: usize, frequency: usize) -> bool {
        (1..=RTKLIB_MAXSAT).contains(&sat)
            && frequency < NFREQ
            && self.ssat[sat - 1].vsat[frequency]
    }

    /// `rb`: the base position the last update used, metres.
    pub fn base_ecef_m(&self) -> [f64; 3] {
        self.rb
    }

    /// Number of `relpos` runs (`epoch`), including runs that stop without a
    /// solution. Updates whose rover fix failed or that had no base
    /// observations do not run `relpos` and are not counted.
    pub fn relative_epochs(&self) -> u64 {
        self.epoch
    }

    fn ib(&self, sat: usize, f: usize) -> usize {
        NP + RTKLIB_MAXSAT * f + sat - 1
    }

    fn initx(&mut self, xi: f64, var: f64, i: usize) {
        let nx = self.nx;
        self.x[i] = xi;
        for j in 0..nx {
            self.p[i + j * nx] = 0.0;
        }
        for j in 0..nx {
            self.p[j + i * nx] = 0.0;
        }
        self.p[i + i * nx] = var;
    }

    fn uses_system(&self, sys: GnssSystem) -> bool {
        self.opt.systems.contains(&sys)
    }

    /// One RTKLIB `rtkpos` call after `pntpos`, returning `rtkpos`'s value:
    /// `Ok(false)` only where the rover fix failed, and `Ok(true)` otherwise,
    /// whether or not `relpos` reached its filter update. [`Self::status`]
    /// carries the `relpos` outcome: [`RelposStatus::None`] where the epoch has
    /// no base observations or `relpos` stopped without a solution, for example
    /// with no common satellite above the mask or fewer than four double
    /// differences.
    ///
    /// Where the rover fix failed or the epoch has no base observations,
    /// `relpos` does not run. [`Self::satellites`] is then the rover fix's
    /// count, [`Self::valid_satellite`] keeps the flags of the last `relpos`
    /// run, and [`Self::relative_epochs`] is unchanged.
    ///
    /// # Errors
    ///
    /// The filter is left unchanged by an epoch it refuses:
    /// [`RelposError::UnknownSatellite`], [`RelposError::ObservationOrder`] and
    /// [`RelposError::RoverAngles`] for malformed epochs,
    /// [`RelposError::NonFiniteObservation`] and
    /// [`RelposError::NonFiniteRoverFix`] for non-finite inputs, and
    /// [`RelposError::NonFiniteState`] where RTKLIB's arithmetic on finite inputs
    /// overflows.
    pub fn update(&mut self, epoch: &RelposEpoch) -> Result<bool, RelposError> {
        let obs = self.convert(epoch)?;
        let before = self.clone();
        let result = self.rtkpos(&epoch.rover_fix, &obs);
        if !self.is_finite() {
            *self = before;
            return Err(RelposError::NonFiniteState);
        }
        Ok(result)
    }

    /// Whether every value the filter reports or carries into the next epoch
    /// is finite.
    fn is_finite(&self) -> bool {
        self.x
            .iter()
            .chain(&self.p)
            .chain(&self.xa)
            .chain(&self.pa)
            .chain(&self.sol.rr)
            .all(|v| v.is_finite())
            && self.sol.ratio.is_finite()
            && self.ssat.iter().all(|s| s.gf.iter().all(|v| v.is_finite()))
    }

    fn rtkpos(&mut self, fix: &RelposRoverFix, obs: &[Obs]) -> bool {
        // rtkpos: base position from the options.
        self.rb = self.opt.base_ecef_m;
        let nu = obs.iter().take_while(|o| o.rcv == 1).count();
        let nr = obs[nu..].iter().take_while(|o| o.rcv == 2).count();
        let previous = self.sol.time;

        self.sol.time = Some(fix.time);
        self.sol.rr = fix.ecef_m;
        self.sol.status = fix.status;
        self.sol.ns = fix.satellites;
        self.sol.ratio = fix.ratio;
        for s in &mut self.ssat {
            s.azel = [0.0; 2];
        }
        for (o, azel) in obs[..nu].iter().zip(&fix.azimuth_elevation_rad) {
            self.ssat[o.sat - 1].azel = *azel;
        }
        if !fix.solved {
            return false;
        }
        if let Some(previous) = previous {
            self.tt = fix.time.seconds_since(previous);
        }
        // outsingle off: the single solution is not reported.
        self.sol.status = RelposStatus::None;
        if nr == 0 {
            return true;
        }
        self.relpos(obs, nu, nr);
        self.epoch += 1;
        true
    }

    fn convert(&self, epoch: &RelposEpoch) -> Result<Vec<Obs>, RelposError> {
        let nf = self.opt.frequencies;
        let mut out = Vec::with_capacity(epoch.observations.len());
        for o in &epoch.observations {
            let sat =
                rtklib_satellite_number(o.system, o.prn).ok_or(RelposError::UnknownSatellite {
                    system: o.system,
                    prn: o.prn,
                })?;
            let finite = o.frequency_hz[..nf]
                .iter()
                .chain(&o.carrier_phase_cycles[..nf])
                .chain(&o.pseudorange_m[..nf])
                .chain(&o.satellite_position_m)
                .chain([&o.satellite_clock_s, &o.ephemeris_variance_m2])
                .all(|v| v.is_finite());
            if !finite {
                return Err(RelposError::NonFiniteObservation {
                    system: o.system,
                    prn: o.prn,
                    receiver: o.receiver,
                });
            }
            out.push(Obs {
                sat,
                rcv: match o.receiver {
                    RelposReceiver::Rover => 1,
                    RelposReceiver::Base => 2,
                },
                sys: o.system,
                time: o.time,
                code: o.codes,
                lli: o.lli.map(|flags| flags & LLI_MASK),
                freq: o.frequency_hz,
                l: o.carrier_phase_cycles,
                p: o.pseudorange_m,
                rs: o.satellite_position_m,
                dts: o.satellite_clock_s,
                var: o.ephemeris_variance_m2,
                svh: o.satellite_health,
            });
        }
        let ordered = out
            .windows(2)
            .all(|w| (w[0].rcv, w[0].sat) < (w[1].rcv, w[1].sat));
        if !ordered {
            return Err(RelposError::ObservationOrder);
        }
        let nu = out.iter().filter(|o| o.rcv == 1).count();
        let fix = &epoch.rover_fix;
        if fix.azimuth_elevation_rad.len() != nu {
            return Err(RelposError::RoverAngles {
                expected: nu,
                found: fix.azimuth_elevation_rad.len(),
            });
        }
        let finite = fix
            .ecef_m
            .iter()
            .chain(fix.azimuth_elevation_rad.as_flattened())
            .all(|v| v.is_finite())
            && fix.ratio.is_finite();
        if !finite {
            return Err(RelposError::NonFiniteRoverFix);
        }
        Ok(out)
    }

    /// RTKLIB `satexclude` without excluded-satellite overrides.
    fn satexclude(&self, o: &Obs) -> bool {
        if o.svh < 0 {
            return true;
        }
        if !self.uses_system(o.sys) {
            return true;
        }
        let mut svh = o.svh;
        if o.sys == GnssSystem::Qzss {
            svh &= 0xFE;
        }
        if o.sys == GnssSystem::Glonass {
            if (svh & 9) != 0 || (svh & 6) == 4 {
                return true;
            }
        } else if svh != 0 {
            return true;
        }
        o.var > MAX_VAR_EPH
    }

    /// RTKLIB `antmodel` without phase-centre variations (`posopt[1]` 0).
    fn antmodel(&self, receiver: usize, azel: [f64; 2]) -> [f64; NFREQ] {
        let cosel = libm::cos(azel[1]);
        let e = [
            libm::sin(azel[0]) * cosel,
            libm::cos(azel[0]) * cosel,
            libm::sin(azel[1]),
        ];
        let del = self.opt.antenna_delta_enu_m[receiver];
        core::array::from_fn(|f| {
            let pco = self.opt.antenna_offset_enu_m[receiver][f];
            let off: [f64; 3] = core::array::from_fn(|j| pco[j] + del[j]);
            -(off[0] * e[0] + off[1] * e[1] + off[2] * e[2]) + 0.0
        })
    }

    /// RTKLIB `zdres` over observations `range` of `w.obs` at receiver `rr`.
    fn zdres(&self, w: &mut Work<'_>, range: core::ops::Range<usize>, rr: &[f64]) -> bool {
        let nf = w.nf;
        for i in range.clone() {
            for k in 0..nf * 2 {
                w.y[k + i * nf * 2] = 0.0;
            }
        }
        if norm(&rr[..3]) <= WGS84_A_M / 2.0 {
            return false;
        }
        let mut rr_ = [rr[0], rr[1], rr[2]];
        if self.opt.solid_earth_tide {
            let disp = solid_tide_displacement(w.obs[range.start].time, &rr_);
            for i in 0..3 {
                rr_[i] += disp[i];
            }
        }
        let receiver = usize::from(w.obs[range.start].rcv == 2);
        let pos = rtklib_ecef2pos(rr_);
        for i in range {
            let o = &w.obs[i];
            let Some((r, e)) = rtklib_geodist(rr_, o.rs) else {
                continue;
            };
            w.e[i * 3..i * 3 + 3].copy_from_slice(&e);
            let azel = rtklib_satazel(pos, e);
            w.azel[i * 2] = azel[0];
            w.azel[i * 2 + 1] = azel[1];
            if azel[1] < self.opt.elevation_mask_rad {
                continue;
            }
            if self.satexclude(o) {
                continue;
            }
            let mut r = r + -C_M_S * o.dts;
            if self.opt.hydrostatic_troposphere {
                let zhd = rtklib_tropmodel_m(90.0 * D2R, pos, 0.0);
                let mapfh = tropmapf(o.time, pos, azel[1]);
                r += mapfh * zhd;
            }
            let dant = self.antmodel(receiver, azel);
            for f in 0..nf {
                w.freq[f + i * nf] = o.freq[f];
                if o.freq[f] == 0.0 {
                    continue;
                }
                if o.l[f] != 0.0 {
                    w.y[f + i * nf * 2] = o.l[f] * C_M_S / o.freq[f] - r - dant[f];
                }
                if o.p[f] != 0.0 {
                    w.y[f + nf + i * nf * 2] = o.p[f] - r - dant[f];
                }
            }
        }
        true
    }

    fn relpos(&mut self, obs: &[Obs], nu: usize, nr: usize) {
        let nf = self.opt.frequencies;
        let n = nu + nr;
        let time = obs[0].time;
        let mut stat = RelposStatus::Float;
        for (index, s) in self.ssat.iter_mut().enumerate() {
            s.sys = sys_of(index + 1);
            s.vsat = [false; NFREQ];
        }
        let mut w = Work {
            obs,
            nf,
            y: vec![0.0; nf * 2 * n],
            e: vec![0.0; 3 * n],
            azel: vec![0.0; 2 * n],
            freq: vec![0.0; nf * n],
        };
        let rb = self.rb;
        if !self.zdres(&mut w, nu..n, &rb) {
            return;
        }
        let dt = time.seconds_since(obs[nu].time);
        self.sol.age = dt as f32;
        if f64::from(self.sol.age).abs() > self.opt.max_age_s {
            return;
        }
        // selsat
        let mut sat = Vec::new();
        let mut iu = Vec::new();
        let mut ir = Vec::new();
        {
            let (mut i, mut j) = (0usize, nu);
            while i < nu && j < n {
                match obs[i].sat.cmp(&obs[j].sat) {
                    core::cmp::Ordering::Less => i += 1,
                    core::cmp::Ordering::Greater => j += 1,
                    core::cmp::Ordering::Equal => {
                        if w.azel[1 + j * 2] >= self.opt.elevation_mask_rad {
                            sat.push(obs[i].sat);
                            iu.push(i);
                            ir.push(j);
                        }
                        i += 1;
                        j += 1;
                    }
                }
            }
        }
        let ns = sat.len();
        if ns == 0 {
            return;
        }
        self.udstate(obs, &sat, &iu, &ir);

        let nx = self.nx;
        let mut xp = self.x.clone();
        let mut pp = self.p.clone();
        let ny = ns * nf * 2 + 2;
        let mut v = vec![0.0; ny];
        let mut h = vec![0.0; nx * ny];
        let mut r = vec![0.0; ny * ny];
        for _ in 0..self.opt.iterations {
            if !self.zdres(&mut w, 0..nu, &xp) {
                stat = RelposStatus::None;
                break;
            }
            let nv = self.ddres(
                &w,
                dt,
                &xp,
                &pp,
                &sat,
                &iu,
                &ir,
                &mut v,
                Some(&mut h),
                &mut r,
            );
            if nv < 4 {
                stat = RelposStatus::None;
                break;
            }
            if !filter(&mut xp, &mut pp, &h, &v, &r, nx, nv) {
                stat = RelposStatus::None;
                break;
            }
        }
        if stat != RelposStatus::None && self.zdres(&mut w, 0..nu, &xp) {
            let _nv = self.ddres(&w, dt, &xp, &pp, &sat, &iu, &ir, &mut v, None, &mut r);
            // valpos only reports large residuals.
            self.x.copy_from_slice(&xp);
            self.p.copy_from_slice(&pp);
            self.sol.ns = 0;
            for &s in &sat {
                for f in 0..nf {
                    if !self.ssat[s - 1].vsat[f] {
                        continue;
                    }
                    self.ssat[s - 1].outc[f] = 0;
                    if f == 0 {
                        self.sol.ns = self.sol.ns.wrapping_add(1);
                    }
                }
            }
            if self.sol.ns < 4 {
                stat = RelposStatus::Differential;
            }
        }
        if stat == RelposStatus::Float {
            let mut bias = vec![0.0; nx];
            let mut xa = vec![0.0; nx];
            if self.manage_amb_lambda(&mut bias, &mut xa, &sat) > 1
                && self.zdres(&mut w, 0..nu, &xa)
            {
                let _nv = self.ddres(&w, dt, &xa, &pp, &sat, &iu, &ir, &mut v, None, &mut r);
                self.nfix += 1;
                if self.nfix >= self.opt.min_fix
                    && self.opt.ambiguity_mode == RelposAmbiguityMode::FixAndHold
                {
                    self.holdamb_update(&xa);
                }
                stat = RelposStatus::Fixed;
            }
        }
        if stat == RelposStatus::Fixed {
            self.sol.rr = [self.xa[0], self.xa[1], self.xa[2]];
        } else {
            self.sol.rr = [self.x[0], self.x[1], self.x[2]];
            self.nfix = 0;
        }
        for o in obs {
            for j in 0..nf {
                if o.l[j] == 0.0 {
                    continue;
                }
                let s = &mut self.ssat[o.sat - 1];
                s.pt[o.rcv - 1][j] = Some(o.time);
            }
        }
        for s in &mut self.ssat {
            for j in 0..nf {
                if !s.vsat[j] {
                    continue;
                }
                if s.lock[j] < 0 || (self.nfix > 0 && s.fix[j] >= 2) {
                    s.lock[j] = s.lock[j].saturating_add(1);
                }
            }
        }
        if stat != RelposStatus::None {
            self.sol.status = stat;
        }
    }

    fn udstate(&mut self, obs: &[Obs], sat: &[usize], iu: &[usize], ir: &[usize]) {
        let tt = self.tt;
        // udpos without dynamics
        if norm(&self.x[..3]) <= WGS84_A_M / 2.0 {
            for i in 0..3 {
                self.initx(self.sol.rr[i], VAR_POS, i);
            }
        }
        if self.opt.mode == RelposMode::Kinematic {
            for i in 0..3 {
                self.initx(self.sol.rr[i], VAR_POS, i);
            }
        }
        self.udbias(tt, obs, sat, iu, ir);
    }

    fn detslp_code(&mut self, o: &Obs) {
        let rcv = o.rcv;
        for f in 0..self.opt.frequencies {
            let code = o.code[f];
            if code == 0 {
                continue;
            }
            let s = &mut self.ssat[o.sat - 1];
            let ccode = s.code[f][rcv - 1];
            if code != ccode {
                s.code[f][rcv - 1] = code;
                if ccode != 0 {
                    s.slip[f] |= LLI_SLIP;
                }
            }
        }
    }

    fn detslp_ll(&mut self, o: &Obs) {
        let tt = self.tt;
        let rcv = o.rcv;
        for f in 0..self.opt.frequencies {
            let s = &mut self.ssat[o.sat - 1];
            let recent = s.pt[rcv - 1][f].is_some_and(|pt| o.time.seconds_since(pt).abs() < DTTOL);
            if (o.l[f] == 0.0 && o.lli[f] == 0) || recent {
                continue;
            }
            // Receiver 1 keeps its LLI in bits 7-6 of the slip byte, receiver 2 in 5-4.
            let shift = if rcv == 1 { 6 } else { 4 };
            let obs_lli = o.lli[f] & LLI_MASK;
            let lli = (s.slip[f] >> shift) & LLI_MASK;
            let mut slip = if tt >= 0.0 { obs_lli } else { lli };
            if ((lli & LLI_HALFC) != 0 && (obs_lli & LLI_HALFC) == 0)
                || ((lli & LLI_HALFC) == 0 && (obs_lli & LLI_HALFC) != 0)
            {
                slip |= LLI_SLIP;
            }
            s.slip[f] = (s.slip[f] & !(3 << shift)) | (obs_lli << shift);
            s.slip[f] |= slip & LLI_MASK;
        }
    }

    fn detslp_gf(&mut self, obs: &[Obs], i: usize, j: usize) {
        if self.opt.slip_threshold_m == 0.0 {
            return;
        }
        let sat = obs[i].sat;
        for k in 0..self.opt.frequencies {
            if self.ssat[sat - 1].slip[k] & LLI_SLIP != 0 {
                return;
            }
        }
        for k in 1..self.opt.frequencies {
            let gf1 = gfobs(obs, i, j, k);
            if gf1 == 0.0 {
                continue;
            }
            let s = &mut self.ssat[sat - 1];
            let gf0 = s.gf[k - 1];
            s.gf[k - 1] = gf1;
            if gf0 != 0.0 && (gf1 - gf0).abs() > self.opt.slip_threshold_m {
                s.slip[0] |= LLI_SLIP;
                s.slip[k] |= LLI_SLIP;
            }
        }
    }

    fn udbias(&mut self, tt: f64, obs: &[Obs], sat: &[usize], iu: &[usize], ir: &[usize]) {
        let nf = self.opt.frequencies;
        let ns = sat.len();
        for &s in sat {
            for k in 0..nf {
                self.ssat[s - 1].slip[k] &= 0xFC;
            }
        }
        // Doppler slip detection is off (`thresdop` 0).
        for i in 0..ns {
            self.detslp_code(&obs[iu[i]]);
            self.detslp_code(&obs[ir[i]]);
            self.detslp_ll(&obs[iu[i]]);
            self.detslp_ll(&obs[ir[i]]);
            self.detslp_gf(obs, iu[i], ir[i]);
        }
        let inst = self.opt.ambiguity_mode == RelposAmbiguityMode::Instantaneous;
        for k in 0..nf {
            for i in 1..=RTKLIB_MAXSAT {
                let s = &mut self.ssat[i - 1];
                s.outc[k] = s.outc[k].wrapping_add(1);
                let reset = s.outc[k] > self.opt.max_outage;
                let j = self.ib(i, k);
                if inst && self.x[j] != 0.0 {
                    self.initx(0.0, 0.0, j);
                } else if reset && self.x[j] != 0.0 {
                    self.initx(0.0, 0.0, j);
                    self.ssat[i - 1].outc[k] = 0;
                }
                if !inst && reset {
                    self.ssat[i - 1].lock[k] = -self.opt.min_lock;
                }
            }
            for &s in sat {
                let j = self.ib(s, k);
                let nx = self.nx;
                self.p[j + j * nx] +=
                    self.opt.bias_process_noise * self.opt.bias_process_noise * tt.abs();
                let st = &mut self.ssat[s - 1];
                let slip = st.slip[k];
                let rejc = st.rejc[k];
                if inst || ((slip & LLI_SLIP) == 0 && rejc < 2) {
                    continue;
                }
                self.x[j] = 0.0;
                st.rejc[k] = 0;
                st.lock[k] = -self.opt.min_lock;
            }
            let mut bias = vec![0.0; ns];
            let mut count = 0usize;
            let mut offset = 0.0;
            for i in 0..ns {
                let cp = sdobs_l(obs, iu[i], ir[i], k);
                let pr = sdobs_p(obs, iu[i], ir[i], k);
                let freqi = obs[iu[i]].freq[k];
                if cp == 0.0 || pr == 0.0 || freqi == 0.0 {
                    continue;
                }
                bias[i] = cp - pr * freqi / C_M_S;
                let j = self.ib(sat[i], k);
                if self.x[j] != 0.0 {
                    offset += bias[i] - self.x[j];
                    count += 1;
                }
            }
            if count > 0 {
                for i in 1..=RTKLIB_MAXSAT {
                    let j = self.ib(i, k);
                    if self.x[j] != 0.0 {
                        self.x[j] += offset / count as f64;
                    }
                }
            }
            for i in 0..ns {
                let j = self.ib(sat[i], k);
                if bias[i] == 0.0 || self.x[j] != 0.0 {
                    continue;
                }
                let std = self.opt.initial_bias_std_cycles;
                self.initx(bias[i], std * std, j);
                if !inst {
                    self.ssat[sat[i] - 1].lock[k] = -self.opt.min_lock;
                }
            }
        }
    }

    /// RTKLIB `varerr` without the SNR and receiver-deviation terms.
    fn varerr(&self, sys: Option<GnssSystem>, el: f64, bl: f64, dt: f64, f: usize) -> f64 {
        let nf = self.opt.frequencies;
        let sinel = libm::sin(el);
        let frq = f % nf;
        let code = f >= nf;
        let mut fact = if code {
            self.opt.code_phase_ratio[frq]
        } else {
            self.opt.code_phase_ratio[frq] / self.opt.code_phase_ratio[0]
        };
        fact *= match sys {
            Some(GnssSystem::Glonass) => 1.5,
            Some(GnssSystem::Sbas) => 3.0,
            Some(GnssSystem::Navic) => 1.5,
            _ => 1.0,
        };
        let a = fact * self.opt.phase_error_m;
        let b = fact * self.opt.phase_error_elevation_m;
        let c = self.opt.phase_error_baseline_m * bl / 1e4;
        let d = C_M_S * self.opt.satellite_clock_stability * dt;
        // Without the ionosphere-free combination RTKLIB scales by 1.0.
        2.0 * (a * a + b * b / sinel / sinel + c * c) + d * d
    }

    /// RTKLIB `ddres`; returns the number of double differences.
    #[allow(clippy::too_many_arguments)]
    fn ddres(
        &mut self,
        w: &Work<'_>,
        dt: f64,
        x: &[f64],
        p: &[f64],
        sat: &[usize],
        iu: &[usize],
        ir: &[usize],
        v: &mut [f64],
        mut h: Option<&mut [f64]>,
        r: &mut [f64],
    ) -> usize {
        let nf = w.nf;
        let nx = self.nx;
        let ns = sat.len();
        let dr: [f64; 3] = core::array::from_fn(|i| x[i] - self.rb[i]);
        let bl = norm(&dr);
        let mut ri = vec![0.0; ns * nf * 2 + 2];
        let mut rj = vec![0.0; ns * nf * 2 + 2];
        let mut nb = Vec::new();
        let y = &w.y;
        let valid =
            |i: usize, j: usize, f: usize| y[f + i * nf * 2] != 0.0 && y[f + j * nf * 2] != 0.0;
        let std0 = self.opt.initial_bias_std_cycles;
        let mut nv = 0usize;
        for m in 0..6 {
            for f in 0..nf * 2 {
                let frq = f % nf;
                let code = f >= nf;
                let mut i: Option<usize> = None;
                for j in 0..ns {
                    let sysi = self.ssat[sat[j] - 1].sys;
                    if !test_sys(sysi, m) || sysi == Some(GnssSystem::Sbas) {
                        continue;
                    }
                    if !valid(iu[j], ir[j], f) {
                        continue;
                    }
                    if i.is_some() && self.ssat[sat[j] - 1].slip[frq] & LLI_SLIP != 0 {
                        continue;
                    }
                    if i.is_none_or(|r| w.azel[1 + iu[j] * 2] >= w.azel[1 + iu[r] * 2]) {
                        i = Some(j);
                    }
                }
                let Some(i) = i else {
                    continue;
                };
                let mut count = 0usize;
                for j in 0..ns {
                    if i == j {
                        continue;
                    }
                    let sysi = self.ssat[sat[i] - 1].sys;
                    let sysj = self.ssat[sat[j] - 1].sys;
                    let freqi = w.freq[frq + iu[i] * nf];
                    let freqj = w.freq[frq + iu[j] * nf];
                    if freqi <= 0.0 || freqj <= 0.0 {
                        continue;
                    }
                    if !test_sys(sysj, m) {
                        continue;
                    }
                    if !valid(iu[j], ir[j], f) {
                        continue;
                    }
                    if let Some(h) = h.as_deref_mut() {
                        h[nv * nx..(nv + 1) * nx].fill(0.0);
                    }
                    v[nv] = (y[f + iu[i] * nf * 2] - y[f + ir[i] * nf * 2])
                        - (y[f + iu[j] * nf * 2] - y[f + ir[j] * nf * 2]);
                    if let Some(h) = h.as_deref_mut() {
                        for k in 0..3 {
                            h[k + nv * nx] = -w.e[k + iu[i] * 3] + w.e[k + iu[j] * 3];
                        }
                    }
                    if !code {
                        let ii = self.ib(sat[i], frq);
                        let jj = self.ib(sat[j], frq);
                        v[nv] -= C_M_S / freqi * x[ii] - C_M_S / freqj * x[jj];
                        if let Some(h) = h.as_deref_mut() {
                            h[ii + nv * nx] = C_M_S / freqi;
                            h[jj + nv * nx] = -C_M_S / freqj;
                        }
                    }
                    let ii = self.ib(sat[i], frq);
                    let jj = self.ib(sat[j], frq);
                    let threshadj =
                        if p[ii + nx * ii] == std0 * std0 || p[jj + nx * jj] == std0 * std0 {
                            10.0
                        } else {
                            1.0
                        };
                    if v[nv].abs() > self.opt.max_innovation_m[usize::from(code)] * threshadj {
                        let s = &mut self.ssat[sat[j] - 1];
                        s.vsat[frq] = false;
                        s.rejc[frq] += 1;
                        continue;
                    }
                    ri[nv] = self.varerr(sysi, w.azel[1 + iu[i] * 2], bl, dt, f);
                    rj[nv] = self.varerr(sysj, w.azel[1 + iu[j] * 2], bl, dt, f);
                    if !code && (w.obs[iu[i]].lli[frq] & LLI_HALFC) != 0 {
                        ri[nv] += 0.01;
                    }
                    if !code && (w.obs[iu[j]].lli[frq] & LLI_HALFC) != 0 {
                        rj[nv] += 0.01;
                    }
                    if !code {
                        self.ssat[sat[i] - 1].vsat[frq] = true;
                        self.ssat[sat[j] - 1].vsat[frq] = true;
                    }
                    nv += 1;
                    count += 1;
                }
                nb.push(count);
            }
        }
        // ddcov
        r[..nv * nv].fill(0.0);
        let mut k = 0;
        for &count in &nb {
            for i in 0..count {
                for j in 0..count {
                    r[k + i + (k + j) * nv] = ri[k + i] + if i == j { rj[k + i] } else { 0.0 };
                }
            }
            k += count;
        }
        nv
    }

    /// RTKLIB `ddidx`.
    fn ddidx(&mut self, ix: &mut Vec<(usize, usize)>, gps: bool, glo: bool, sbs: bool) {
        let nf = self.opt.frequencies;
        let na = self.na;
        for s in &mut self.ssat {
            s.fix = [0; NFREQ];
        }
        ix.clear();
        for m in 0..6 {
            let nofix =
                (m == 0 && !gps) || (m == 1 && !glo) || (m == 3 && !self.opt.beidou_ambiguities);
            for f in 0..nf {
                let k = na + f * RTKLIB_MAXSAT;
                let mut reference = None;
                for i in k..k + RTKLIB_MAXSAT {
                    let s = &self.ssat[i - k];
                    if self.x[i] == 0.0 || !test_sys(s.sys, m) || !s.vsat[f] {
                        continue;
                    }
                    let good = s.lock[f] >= 0
                        && (s.slip[f] & LLI_HALFC) == 0
                        && s.azel[1] >= self.opt.ambiguity_elevation_mask_rad
                        && !nofix;
                    if good {
                        self.ssat[i - k].fix[f] = 2;
                        reference = Some(i);
                        break;
                    }
                    self.ssat[i - k].fix[f] = 1;
                }
                let Some(i) = reference else {
                    continue;
                };
                let mut n = 0;
                for j in k..k + RTKLIB_MAXSAT {
                    let s = &self.ssat[j - k];
                    if i == j || self.x[j] == 0.0 || !test_sys(s.sys, m) || !s.vsat[f] {
                        continue;
                    }
                    if !sbs && sys_of(j - k + 1) == Some(GnssSystem::Sbas) {
                        continue;
                    }
                    let good = s.lock[f] >= 0
                        && (s.slip[f] & LLI_HALFC) == 0
                        && s.vsat[f]
                        && s.azel[1] >= self.opt.ambiguity_elevation_mask_rad
                        && !nofix;
                    if good {
                        ix.push((i, j));
                        self.ssat[j - k].fix[f] = 2;
                        n += 1;
                    } else {
                        self.ssat[j - k].fix[f] = 1;
                    }
                }
                if n == 0 {
                    self.ssat[i - k].fix[f] = 1;
                }
            }
        }
    }

    /// RTKLIB `restamb`.
    fn restamb(&self, bias: &[f64], xa: &mut [f64]) {
        let nf = self.opt.frequencies;
        xa[..self.nx].copy_from_slice(&self.x);
        xa[..self.na].copy_from_slice(&self.xa);
        let mut nv = 0;
        for m in 0..6 {
            for f in 0..nf {
                let index: Vec<usize> = (0..RTKLIB_MAXSAT)
                    .filter(|&i| test_sys(self.ssat[i].sys, m) && self.ssat[i].fix[f] == 2)
                    .map(|i| self.ib(i + 1, f))
                    .collect();
                if index.len() < 2 {
                    continue;
                }
                xa[index[0]] = self.x[index[0]];
                for &target in &index[1..] {
                    xa[target] = xa[index[0]] - bias[nv];
                    nv += 1;
                }
            }
        }
    }

    /// RTKLIB `resamb_LAMBDA`; returns the double differences fixed, or -1.
    fn resamb_lambda(
        &mut self,
        bias: &mut [f64],
        xa: &mut [f64],
        gps: bool,
        glo: bool,
        sbs: bool,
    ) -> i32 {
        let nx = self.nx;
        let na = self.na;
        self.sol.ratio = 0.0;
        self.nb_ar = 0;
        let mut ix = Vec::new();
        self.ddidx(&mut ix, gps, glo, sbs);
        let nb = ix.len();
        if (nb as i64) < i64::from(self.opt.min_fix_satellites) - 1 {
            return -1;
        }
        self.nb_ar = nb as i32;
        let mut y: Vec<f64> = ix.iter().map(|&(a, b)| self.x[a] - self.x[b]).collect();
        let mut dp = vec![0.0; nb * (nx - na)];
        for j in 0..nx - na {
            for (i, &(a, b)) in ix.iter().enumerate() {
                dp[i + j * nb] = self.p[a + (na + j) * nx] - self.p[b + (na + j) * nx];
            }
        }
        let mut qb = vec![0.0; nb * nb];
        for (j, &(a, b)) in ix.iter().enumerate() {
            for i in 0..nb {
                qb[i + j * nb] = dp[i + (a - na) * nb] - dp[i + (b - na) * nb];
            }
        }
        let mut qab = vec![0.0; na * nb];
        for (j, &(a, b)) in ix.iter().enumerate() {
            for i in 0..na {
                qab[i + j * na] = self.p[i + a * nx] - self.p[i + b * nx];
            }
        }
        let Some((fixed, s)) = rtklib_lambda(&y, &qb, self.opt.ratio_threshold) else {
            return 0;
        };
        self.sol.ratio = if s[0] > 0.0 {
            (s[1] / s[0]) as f32
        } else {
            0.0
        };
        if f64::from(self.sol.ratio) > 999.9 {
            self.sol.ratio = 999.9;
        }
        if self.opt.min_ratio_threshold != self.opt.max_ratio_threshold {
            const AR_POLY: [[f64; 5]; 3] = [
                [
                    -1.94058448e-01,
                    -7.79023476e+00,
                    1.24231120e+02,
                    -4.03126050e+02,
                    3.50413202e+02,
                ],
                [
                    6.42237302e-01,
                    -8.39813962e+00,
                    2.92107285e+01,
                    -2.37577308e+01,
                    -1.14307128e+00,
                ],
                [
                    -2.22600390e-02,
                    3.23169103e-01,
                    -1.39837429e+00,
                    2.19282996e+00,
                    -5.34583971e-02,
                ],
            ];
            let nb1 = nb.min(50) as f64;
            let mut coeff = [0.0; 3];
            for (c, poly) in coeff.iter_mut().zip(AR_POLY) {
                *c = poly[0];
                for &term in &poly[1..] {
                    *c = *c * self.opt.ratio_threshold + term;
                }
            }
            let mut thres = coeff[0] as f32;
            for &c in &coeff[1..] {
                thres = (f64::from(thres) * 1.0 / (nb1 + 1.0) + c) as f32;
            }
            let lo = self.opt.min_ratio_threshold;
            let hi = self.opt.max_ratio_threshold;
            let clamped = if f64::from(thres) >= lo {
                f64::from(thres)
            } else {
                lo
            };
            self.sol.thres = (if clamped <= hi { clamped } else { hi }) as f32;
        } else {
            self.sol.thres = self.opt.ratio_threshold as f32;
        }
        if !(s[0] <= 0.0 || s[1] / s[0] >= f64::from(self.sol.thres)) {
            return 0;
        }
        for i in 0..na {
            self.xa[i] = self.x[i];
            for j in 0..na {
                self.pa[i + j * na] = self.p[i + j * nx];
            }
        }
        bias[..nb].copy_from_slice(&fixed[..nb]);
        for (value, integer) in y.iter_mut().zip(&fixed) {
            *value -= integer;
        }
        if !matinv(&mut qb, nb) {
            return 0;
        }
        let mut db = vec![0.0; nb];
        matmul([false, false], nb, 1, nb, &qb, &y, &mut db, None);
        matmul(
            [false, false],
            na,
            1,
            nb,
            &qab,
            &db,
            &mut self.xa,
            Some(false),
        );
        let mut qq = vec![0.0; na * nb];
        matmul([false, false], na, nb, nb, &qab, &qb, &mut qq, None);
        matmul(
            [false, true],
            na,
            na,
            nb,
            &qq,
            &qab,
            &mut self.pa,
            Some(false),
        );
        self.restamb(bias, xa);
        nb as i32
    }

    /// RTKLIB `manage_amb_LAMBDA`.
    fn manage_amb_lambda(&mut self, bias: &mut [f64], xa: &mut [f64], sat: &[usize]) -> i32 {
        let nf = self.opt.frequencies;
        let nx = self.nx;
        let ns = sat.len();
        let mut posvar = 0.0_f32;
        for i in 0..3 {
            posvar = (f64::from(posvar) + self.p[i + i * nx]) as f32;
        }
        posvar = (f64::from(posvar) / 3.0) as f32;
        if self.opt.ambiguity_mode == RelposAmbiguityMode::Off
            || self.opt.ratio_threshold < 1.0
            || f64::from(posvar) > self.opt.max_position_variance_m2
        {
            self.sol.ratio = 0.0;
            self.sol.prev_ratio1 = 0.0;
            self.sol.prev_ratio2 = 0.0;
            self.nb_ar = 0;
            return 0;
        }
        let mut lockc = [0i32; NFREQ];
        let mut excsat = 0usize;
        if self.sol.prev_ratio2 < self.sol.thres && self.nb_ar >= self.opt.min_drop_satellites {
            let mut i = 0;
            if self.excsat != 0 {
                while i < ns {
                    if self.excsat == sat[i] {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                if i >= ns {
                    i = 0;
                }
            }
            while i < ns {
                for f in 0..nf {
                    let s = &self.ssat[sat[i] - 1];
                    if s.vsat[f] && s.lock[f] >= 0 && s.azel[1] >= self.opt.elevation_mask_rad {
                        excsat = sat[i];
                        break;
                    }
                }
                if excsat != 0 {
                    break;
                }
                i += 1;
            }
            if excsat != 0 {
                for f in 0..nf {
                    lockc[f] = self.ssat[excsat - 1].lock[f];
                    self.ssat[excsat - 1].lock[f] = -self.nb_ar;
                }
            }
            self.excsat = excsat;
        }
        let gps1 = true;
        let glo1 = self.uses_system(GnssSystem::Glonass)
            && self.opt.glonass_ambiguity_mode != RelposGlonassAmbiguityMode::Off;
        let sbas1 = self.uses_system(GnssSystem::Glonass) || self.uses_system(GnssSystem::Sbas);
        let mut nb = self.resamb_lambda(bias, xa, gps1, glo1, sbas1);
        let ratio1 = self.sol.ratio;
        if self.opt.ambiguity_filter {
            let mut rerun = false;
            let thres = self.sol.thres;
            let ratio = self.sol.ratio;
            if nb >= 0
                && self.sol.prev_ratio2 >= thres
                && (ratio < thres
                    || (f64::from(ratio) < self.opt.ratio_threshold * 1.1
                        && f64::from(ratio) < f64::from(self.sol.prev_ratio1) / 2.0))
            {
                let mut dly = 2;
                for &s in sat {
                    for f in 0..nf {
                        let st = &mut self.ssat[s - 1];
                        if st.fix[f] != 2 {
                            continue;
                        }
                        if st.lock[f] == 0 {
                            st.lock[f] = (-self.opt.min_lock).saturating_sub(dly);
                            dly += 2;
                            rerun = true;
                        }
                    }
                }
            }
            if rerun {
                nb = self.resamb_lambda(bias, xa, gps1, glo1, sbas1);
            }
        }
        self.sol.prev_ratio1 = ratio1;
        if excsat != 0
            && self.sol.ratio < self.sol.thres
            && f64::from(self.sol.ratio) < 1.5 * f64::from(self.sol.prev_ratio2)
        {
            self.ssat[excsat - 1].lock[..nf].copy_from_slice(&lockc[..nf]);
        }
        self.sol.prev_ratio1 = if ratio1 > 0.0 { ratio1 } else { self.sol.ratio };
        self.sol.prev_ratio2 = self.sol.ratio;
        nb
    }

    /// RTKLIB `holdamb`.
    fn holdamb_update(&mut self, xa: &[f64]) {
        let nf = self.opt.frequencies;
        let nx = self.nx;
        let nb = nx - self.na;
        let mut v = vec![0.0; nb];
        let mut h = vec![0.0; nb * nx];
        let mut nv = 0;
        for m in 0..6 {
            for f in 0..nf {
                let mut index = Vec::new();
                for i in 0..RTKLIB_MAXSAT {
                    let s = &self.ssat[i];
                    if !test_sys(s.sys, m)
                        || s.fix[f] != 2
                        || s.azel[1] < self.opt.hold_elevation_mask_rad
                    {
                        continue;
                    }
                    index.push(self.ib(i + 1, f));
                    self.ssat[i].fix[f] = 3;
                }
                for i in 1..index.len() {
                    v[nv] = (xa[index[0]] - xa[index[i]]) - (self.x[index[0]] - self.x[index[i]]);
                    h[index[0] + nv * nx] = 1.0;
                    h[index[i] + nv * nx] = -1.0;
                    nv += 1;
                }
            }
        }
        if self.opt.ambiguity_mode == RelposAmbiguityMode::FixAndHold
            && (nv as i64) < i64::from(self.opt.min_hold_satellites)
        {
            return;
        }
        self.holdamb = true;
        let mut r = vec![0.0; nv * nv];
        for i in 0..nv {
            r[i + i * nv] = self.opt.hold_variance_cycles2;
        }
        let _ = filter(&mut self.x, &mut self.p, &h, &v, &r, nx, nv);
    }
}

/// RTKLIB `lambda(nb, 2, ...)`: the best candidate as RTKLIB's `solve` forms
/// it, `F = Z' \ E` through `matinv`, which can differ from the integers in the
/// last place, and the two residuals. `None` where RTKLIB reports an error.
/// Where RTKLIB's binary64 decorrelation is not exact, the exact integers of
/// [`crate::ils::lambda_ils_search`] stand in.
fn rtklib_lambda(cycles: &[f64], qb: &[f64], ratio_threshold: f64) -> Option<(Vec<f64>, [f64; 2])> {
    let n = cycles.len();
    if let Some((z, e, s)) = crate::ils::rtklib_lambda_decorrelated(cycles, qb) {
        let mut inverse: Vec<f64> = z.iter().map(|&v| v as f64).collect();
        if !matinv(&mut inverse, n) {
            return None;
        }
        let e: Vec<f64> = e.iter().map(|&v| v as f64).collect();
        let mut f = vec![0.0; n * 2];
        matmul([true, false], n, 2, n, &inverse, &e, &mut f, None);
        f.truncate(n);
        return Some((f, s));
    }
    // `LD` reads the lower triangle.
    let covariance: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if j <= i { qb[i + j * n] } else { qb[j + i * n] })
                .collect()
        })
        .collect();
    let search = crate::ils::lambda_ils_search(cycles, &covariance, ratio_threshold).ok()?;
    let second = search.second_best_score?;
    Some((
        search.fixed.iter().map(|&v| v as f64).collect(),
        [search.best_score, second],
    ))
}

/// RTKLIB `sdobs` for carrier phase.
fn sdobs_l(obs: &[Obs], i: usize, j: usize, k: usize) -> f64 {
    let (pi, pj) = (obs[i].l[k], obs[j].l[k]);
    if pi == 0.0 || pj == 0.0 {
        0.0
    } else {
        pi - pj
    }
}

/// RTKLIB `sdobs` for pseudorange.
fn sdobs_p(obs: &[Obs], i: usize, j: usize, k: usize) -> f64 {
    let (pi, pj) = (obs[i].p[k], obs[j].p[k]);
    if pi == 0.0 || pj == 0.0 {
        0.0
    } else {
        pi - pj
    }
}

/// RTKLIB `gfobs`: single-differenced geometry-free phase between carriers 1 and `k`.
fn gfobs(obs: &[Obs], i: usize, j: usize, k: usize) -> f64 {
    let freq1 = obs[i].freq[0];
    let freq2 = obs[i].freq[k];
    let l1 = sdobs_l(obs, i, j, 0);
    let l2 = sdobs_l(obs, i, j, k);
    if freq1 == 0.0 || freq2 == 0.0 || l1 == 0.0 || l2 == 0.0 {
        return 0.0;
    }
    l1 * C_M_S / freq1 - l2 * C_M_S / freq2
}

/// RTKLIB `tropmapf` without `IERS_MODEL`: the Niell hydrostatic factor.
fn tropmapf(time: RtklibEpoch, pos: Wgs84Geodetic, el: f64) -> f64 {
    if pos.height_m < -1000.0 || pos.height_m > 20000.0 {
        return 0.0;
    }
    niell_mapping(el, pos.lat_rad, pos.height_m, time.day_of_year()).mh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_difference_residual_without_troposphere() {
        let receiver = [WGS84_A_M, 0.0, 0.0];
        let position = [WGS84_A_M + 20_000_000.0, 0.0, 0.0];
        let observations = [Obs {
            sat: 1,
            rcv: 1,
            sys: GnssSystem::Gps,
            time: RtklibEpoch::new(0, 0.0).unwrap(),
            code: [1, 0, 0],
            lli: [0; NFREQ],
            freq: [crate::constants::F_L1_HZ, 0.0, 0.0],
            l: [0.0; NFREQ],
            p: [20_000_000.0, 0.0, 0.0],
            rs: position,
            dts: 0.0,
            var: 0.0,
            svh: 0,
        }];
        let options = RelposOptions {
            dynamics: false,
            frequencies: 1,
            systems: vec![GnssSystem::Gps],
            hydrostatic_troposphere: false,
            ..Default::default()
        };
        let default_options = RelposOptions {
            hydrostatic_troposphere: RelposOptions::default().hydrostatic_troposphere,
            ..options.clone()
        };
        let filter = RtklibRelpos::new(options).unwrap();
        let mut work = Work {
            obs: &observations,
            nf: 1,
            y: vec![0.0; 2],
            e: vec![0.0; 3],
            azel: vec![0.0; 2],
            freq: vec![0.0; 1],
        };
        assert!(filter.zdres(&mut work, 0..1, &receiver));
        assert_eq!(work.y[1].to_bits(), 0.0_f64.to_bits());
        let default_filter = RtklibRelpos::new(default_options).unwrap();
        assert!(default_filter.zdres(&mut work, 0..1, &receiver));
        // At the zenith, the Niell mapping factor is one. The default retains
        // RTKLIB's hydrostatic delay in the code residual.
        let zhd = rtklib_tropmodel_m(90.0 * D2R, rtklib_ecef2pos(receiver), 0.0);
        assert_eq!(
            work.y[1].to_bits(),
            (20_000_000.0 - (20_000_000.0 + zhd)).to_bits()
        );
    }
}
