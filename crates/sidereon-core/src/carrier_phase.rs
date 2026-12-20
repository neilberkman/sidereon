//! Carrier-phase combinations, cycle-slip detection, and Hatch smoothing.
//!
//! This module owns the language-independent modeling behind Sidereon'
//! `CarrierPhase` API: phase-cycle conversion, geometry-free and
//! Melbourne-Wubbena combinations, loss-of-lock/GF/MW/data-gap cycle-slip
//! classification, and single/dual-frequency Hatch smoothing.

use crate::astro::time::ExactEpoch;
use crate::combinations;
use crate::constants::C_M_S;
use crate::tolerances::FREQUENCY_DENOMINATOR_EPS_HZ;
use crate::validate;
use num_rational::BigRational;
use num_traits::ToPrimitive;

/// Frequency separation below which wide-lane / narrow-lane denominators are
/// treated as degenerate, hertz.
pub use crate::tolerances::FREQUENCY_DENOMINATOR_EPS_HZ as FREQ_EPSILON_HZ;

/// Default geometry-free cycle-slip threshold, meters.
pub const DEFAULT_GF_THRESHOLD_M: f64 = 0.05;

/// Default Melbourne-Wubbena cycle-slip threshold, wide-lane cycles.
pub const DEFAULT_MW_THRESHOLD_CYCLES: f64 = 4.0;

/// Default maximum gap between consecutive usable arc samples, seconds.
pub const DEFAULT_MIN_ARC_GAP_S: f64 = 300.0;

pub(crate) const MIN_HATCH_WINDOW_CAP: usize = 1;

/// Default Hatch carrier-smoothing window cap, in epochs.
///
/// The smoothing window length is held to at most this many epochs so the code
/// noise keeps averaging down while the carrier-phase ambiguity contribution
/// stays bounded. This is the value every binding hardcodes and the core
/// smoothing goldens run with (the `smooth_code` / `smooth_iono_free_code`
/// tests pass `100`). Feeds the `hatch_window_cap` argument of
/// [`smooth_code`] and [`smooth_iono_free_code`]; the floor enforced internally
/// is `MIN_HATCH_WINDOW_CAP`.
pub const DEFAULT_HATCH_WINDOW_CAP: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InvalidHatchWindowCap;

/// Error produced by carrier-phase scalar combinations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarrierPhaseError {
    /// The denominator for a frequency combination is degenerate.
    EqualFrequencies,
    /// Cycle-to-meter conversion requires a positive carrier frequency.
    InvalidFrequency,
    /// Observation values must be finite and produce finite combinations.
    InvalidObservation,
    /// Cycle-slip and smoothing thresholds must be finite and in range.
    InvalidThreshold,
}

impl core::fmt::Display for CarrierPhaseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EqualFrequencies => write!(f, "equal carrier frequencies"),
            Self::InvalidFrequency => write!(f, "carrier frequency must be positive"),
            Self::InvalidObservation => write!(f, "carrier observations must be finite"),
            Self::InvalidThreshold => write!(f, "carrier thresholds must be finite and sane"),
        }
    }
}

impl std::error::Error for CarrierPhaseError {}

/// One epoch in a single-satellite carrier-phase arc.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArcEpoch {
    /// Band-1 carrier phase, cycles.
    pub phi1_cycles: Option<f64>,
    /// Band-2 carrier phase, cycles.
    pub phi2_cycles: Option<f64>,
    /// Band-1 code pseudorange, meters.
    pub p1_m: Option<f64>,
    /// Band-2 code pseudorange, meters.
    pub p2_m: Option<f64>,
    /// Band-1 loss-of-lock indicator.
    pub lli1: Option<i64>,
    /// Band-2 loss-of-lock indicator.
    pub lli2: Option<i64>,
    /// Band-1 carrier frequency, hertz. `None` means the epoch is skipped.
    pub f1_hz: Option<f64>,
    /// Band-2 carrier frequency, hertz. `None` means the epoch is skipped.
    pub f2_hz: Option<f64>,
    /// Comparable epoch coordinate in seconds, when the caller can supply one.
    pub gap_time_s: Option<f64>,
    /// The epoch held exactly, when the caller can supply one. When this epoch
    /// and the one it is compared with both carry one, the data-gap test
    /// compares their exact difference with the threshold, read as the decimal
    /// it states, and `gap_time_s` is not used for it.
    pub gap_epoch: Option<ExactEpoch>,
}

/// Options controlling cycle-slip classification.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CycleSlipOptions {
    /// Geometry-free step threshold, meters.
    pub gf_threshold_m: f64,
    /// Melbourne-Wubbena step threshold, wide-lane cycles.
    pub mw_threshold_cycles: f64,
    /// Data-gap threshold, seconds.
    pub min_arc_gap_s: f64,
}

impl Default for CycleSlipOptions {
    fn default() -> Self {
        Self {
            gf_threshold_m: DEFAULT_GF_THRESHOLD_M,
            mw_threshold_cycles: DEFAULT_MW_THRESHOLD_CYCLES,
            min_arc_gap_s: DEFAULT_MIN_ARC_GAP_S,
        }
    }
}

/// Reason a carrier arc was split at an epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlipReason {
    /// Loss-of-lock indicator bit 0 was set on either band.
    Lli,
    /// Gap to the previous usable sample exceeded the configured threshold.
    DataGap,
    /// Geometry-free phase step exceeded the configured threshold.
    GeometryFree,
    /// Melbourne-Wubbena step exceeded the configured wide-lane-cycle threshold.
    MelbourneWubbena,
}

/// Cycle-slip classification for one input epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct SlipResult {
    /// Whether any slip reason was flagged.
    pub slip: bool,
    /// Slip reasons in deterministic Sidereon API order.
    pub reasons: Vec<SlipReason>,
    /// Current geometry-free phase, meters, when computable.
    pub gf_m: Option<f64>,
    /// Current Melbourne-Wubbena combination, meters, when computable.
    pub mw_m: Option<f64>,
    /// Whether the epoch was skipped because a frequency was unavailable.
    pub skipped: bool,
}

/// Hatch-smoothed single-frequency code output for one epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothCodeResult {
    /// Smoothed code pseudorange, meters, when computable.
    pub p_smooth_m: Option<f64>,
    /// Hatch window length used at this epoch.
    pub window: usize,
    /// True when a prior running window was reset by a slip at this epoch.
    pub reset: bool,
}

/// Hatch-smoothed ionosphere-free code output for one epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IonoFreeSmoothResult {
    /// Smoothed ionosphere-free code pseudorange, meters, when computable.
    pub p_smooth_m: Option<f64>,
    /// Instantaneous ionosphere-free code, meters.
    pub p_if_m: Option<f64>,
    /// Instantaneous ionosphere-free carrier phase, meters.
    pub l_if_m: Option<f64>,
    /// Hatch window length used at this epoch.
    pub window: usize,
    /// True when a prior running window was reset by a slip at this epoch.
    pub reset: bool,
}

/// Carrier phase in meters, `L = c / f * phi`.
pub fn phase_meters(phi_cycles: f64, f_hz: f64) -> Result<f64, CarrierPhaseError> {
    let f_hz = validate_frequency(f_hz, "f_hz")?;
    let phi_cycles = validate_observation(phi_cycles, "phi_cycles")?;
    let phase = C_M_S / f_hz * phi_cycles;
    let phase = if phase.is_finite() {
        phase
    } else {
        exact_phase(phi_cycles, f_hz)
            .and_then(|v| v.to_f64())
            .ok_or(CarrierPhaseError::InvalidObservation)?
    };
    validate_observation(phase, "phase_m")
}

fn exact_phase(phi_cycles: f64, f_hz: f64) -> Option<BigRational> {
    Some(
        BigRational::from_float(phi_cycles)? * BigRational::from_float(C_M_S)?
            / BigRational::from_float(f_hz)?,
    )
}

/// Geometry-free phase combination `L_GF = L1 - L2`, meters.
pub fn geometry_free(l1_m: f64, l2_m: f64) -> Result<f64, CarrierPhaseError> {
    let l1_m = validate_observation(l1_m, "l1_m")?;
    let l2_m = validate_observation(l2_m, "l2_m")?;
    validate_observation(l1_m - l2_m, "geometry_free_m")
}

/// Wide-lane wavelength `lambda_WL = c / (f1 - f2)`, meters.
pub fn wide_lane_wavelength(f1_hz: f64, f2_hz: f64) -> Result<f64, CarrierPhaseError> {
    let f1_hz = validate_frequency(f1_hz, "f1_hz")?;
    let f2_hz = validate_frequency(f2_hz, "f2_hz")?;
    if (f1_hz - f2_hz).abs() < FREQUENCY_DENOMINATOR_EPS_HZ {
        Err(CarrierPhaseError::EqualFrequencies)
    } else {
        Ok(C_M_S / (f1_hz - f2_hz))
    }
}

/// Narrow-lane code `P_NL = (f1*P1 + f2*P2) / (f1 + f2)`, meters.
pub fn narrow_lane_code(
    p1_m: f64,
    p2_m: f64,
    f1_hz: f64,
    f2_hz: f64,
) -> Result<f64, CarrierPhaseError> {
    let f1_hz = validate_frequency(f1_hz, "f1_hz")?;
    let f2_hz = validate_frequency(f2_hz, "f2_hz")?;
    let p1_m = validate_observation(p1_m, "p1_m")?;
    let p2_m = validate_observation(p2_m, "p2_m")?;
    if (f1_hz + f2_hz).abs() < FREQUENCY_DENOMINATOR_EPS_HZ {
        Err(CarrierPhaseError::EqualFrequencies)
    } else {
        let result = narrow_lane_value(p1_m, p2_m, f1_hz, f2_hz)
            .or_else(|| exact_narrow_lane(p1_m, p2_m, f1_hz, f2_hz)?.to_f64())
            .ok_or(CarrierPhaseError::InvalidObservation)?;
        validate_observation(result, "p_nl_m")
    }
}

fn narrow_lane_value(p1: f64, p2: f64, f1: f64, f2: f64) -> Option<f64> {
    let denominator = f1 + f2;
    let a = f1 * p1;
    let b = f2 * p2;
    let numerator = a + b;
    let value = numerator / denominator;
    (denominator.is_finite()
        && (p1 == 0.0 || a.is_normal())
        && (p2 == 0.0 || b.is_normal())
        && (value.is_normal() || numerator == 0.0))
        .then_some(value)
}

fn exact_narrow_lane(p1: f64, p2: f64, f1: f64, f2: f64) -> Option<BigRational> {
    let f1 = BigRational::from_float(f1)?;
    let f2 = BigRational::from_float(f2)?;
    Some((&f1 * BigRational::from_float(p1)? + &f2 * BigRational::from_float(p2)?) / (f1 + f2))
}

/// Melbourne-Wubbena combination, meters.
pub fn melbourne_wubbena(
    phi1_cycles: f64,
    phi2_cycles: f64,
    p1_m: f64,
    p2_m: f64,
    f1_hz: f64,
    f2_hz: f64,
) -> Result<f64, CarrierPhaseError> {
    melbourne_wubbena_output(phi1_cycles, phi2_cycles, p1_m, p2_m, f1_hz, f2_hz, false)
}

/// Code-minus-carrier diagnostic `CMC = P - L`, meters.
pub fn code_minus_carrier(p_m: f64, phi_cycles: f64, f_hz: f64) -> Result<f64, CarrierPhaseError> {
    let p_m = validate_observation(p_m, "p_m")?;
    let f_hz = validate_frequency(f_hz, "f_hz")?;
    let phi_cycles = validate_observation(phi_cycles, "phi_cycles")?;
    let l_m = C_M_S / f_hz * phi_cycles;
    let result = p_m - l_m;
    let result = if result.is_finite() {
        result
    } else {
        exact_phase(phi_cycles, f_hz)
            .and_then(|phase| (BigRational::from_float(p_m)? - phase).to_f64())
            .ok_or(CarrierPhaseError::InvalidObservation)?
    };
    validate_observation(result, "code_minus_carrier_m")
}

/// Melbourne-Wubbena wide-lane ambiguity estimate in wide-lane cycles,
/// `(MW combination) / lambda_WL`.
pub fn wide_lane_cycles(
    phi1_cycles: f64,
    phi2_cycles: f64,
    p1_m: f64,
    p2_m: f64,
    f1_hz: f64,
    f2_hz: f64,
) -> Result<f64, CarrierPhaseError> {
    melbourne_wubbena_output(phi1_cycles, phi2_cycles, p1_m, p2_m, f1_hz, f2_hz, true)
}

fn melbourne_wubbena_output(
    phi1_cycles: f64,
    phi2_cycles: f64,
    p1_m: f64,
    p2_m: f64,
    f1_hz: f64,
    f2_hz: f64,
    in_cycles: bool,
) -> Result<f64, CarrierPhaseError> {
    let lambda_wl = wide_lane_wavelength(f1_hz, f2_hz)?;
    let p1_m = validate_observation(p1_m, "p1_m")?;
    let p2_m = validate_observation(p2_m, "p2_m")?;
    let phi1_cycles = validate_observation(phi1_cycles, "phi1_cycles")?;
    let phi2_cycles = validate_observation(phi2_cycles, "phi2_cycles")?;
    if let Some(p_nl) = narrow_lane_value(p1_m, p2_m, f1_hz, f2_hz) {
        let phase_m = (phi1_cycles - phi2_cycles) * C_M_S / (f1_hz - f2_hz);
        let mw = phase_m - p_nl;
        let result = if in_cycles { mw / lambda_wl } else { mw };
        if result.is_finite()
            && (!in_cycles || phase_m.is_normal() || phi1_cycles == phi2_cycles)
            && (!in_cycles || !mw.is_subnormal())
        {
            return Ok(result);
        }
    }
    // Keep both lanes exact up to the requested unit. The code in
    // metres can be below binary64 range even for a normal cycle count.
    let exact = || {
        let wavelength = BigRational::from_float(C_M_S)?
            / (BigRational::from_float(f1_hz)? - BigRational::from_float(f2_hz)?);
        let phase = BigRational::from_float(phi1_cycles)? - BigRational::from_float(phi2_cycles)?;
        let code = exact_narrow_lane(p1_m, p2_m, f1_hz, f2_hz)?;
        if in_cycles {
            (phase - code / wavelength).to_f64()
        } else {
            (wavelength * phase - code).to_f64()
        }
    };
    validate_observation(
        exact().ok_or(CarrierPhaseError::InvalidObservation)?,
        if in_cycles {
            "wide_lane_cycles"
        } else {
            "melbourne_wubbena_m"
        },
    )
}

fn validate_frequency(f_hz: f64, field: &'static str) -> Result<f64, CarrierPhaseError> {
    validate::finite_positive(f_hz, field).map_err(|_| CarrierPhaseError::InvalidFrequency)
}

fn validate_observation(value: f64, field: &'static str) -> Result<f64, CarrierPhaseError> {
    validate::finite(value, field).map_err(|_| CarrierPhaseError::InvalidObservation)
}

fn validate_optional_observation(
    value: Option<f64>,
    field: &'static str,
) -> Result<(), CarrierPhaseError> {
    match value {
        Some(value) => validate_observation(value, field).map(|_| ()),
        None => Ok(()),
    }
}

fn validate_optional_frequency(
    value: Option<f64>,
    field: &'static str,
) -> Result<(), CarrierPhaseError> {
    match value {
        Some(value) => validate_frequency(value, field).map(|_| ()),
        None => Ok(()),
    }
}

fn validate_options(options: CycleSlipOptions) -> Result<(), CarrierPhaseError> {
    validate::finite_nonneg(options.gf_threshold_m, "gf_threshold_m")
        .map_err(|_| CarrierPhaseError::InvalidThreshold)?;
    validate::finite_nonneg(options.mw_threshold_cycles, "mw_threshold_cycles")
        .map_err(|_| CarrierPhaseError::InvalidThreshold)?;
    validate::finite_positive(options.min_arc_gap_s, "min_arc_gap_s")
        .map_err(|_| CarrierPhaseError::InvalidThreshold)?;
    Ok(())
}

fn validate_arc_epoch(ep: &ArcEpoch) -> Result<(), CarrierPhaseError> {
    validate_optional_observation(ep.phi1_cycles, "phi1_cycles")?;
    validate_optional_observation(ep.phi2_cycles, "phi2_cycles")?;
    validate_optional_observation(ep.p1_m, "p1_m")?;
    validate_optional_observation(ep.p2_m, "p2_m")?;
    validate_optional_frequency(ep.f1_hz, "f1_hz")?;
    validate_optional_frequency(ep.f2_hz, "f2_hz")?;
    validate_optional_observation(ep.gap_time_s, "gap_time_s")
}

pub(crate) fn validate_hatch_window_cap(
    hatch_window_cap: usize,
) -> Result<usize, InvalidHatchWindowCap> {
    if hatch_window_cap < MIN_HATCH_WINDOW_CAP {
        Err(InvalidHatchWindowCap)
    } else {
        Ok(hatch_window_cap)
    }
}

fn clamp_hatch_window_cap(hatch_window_cap: usize) -> usize {
    validate_hatch_window_cap(hatch_window_cap).unwrap_or(MIN_HATCH_WINDOW_CAP)
}

/// Detect cycle slips on a time-ordered single-satellite arc.
pub fn detect_cycle_slips(
    arc: &[ArcEpoch],
    options: CycleSlipOptions,
) -> Result<Vec<SlipResult>, CarrierPhaseError> {
    validate_options(options)?;
    let mut results = Vec::with_capacity(arc.len());
    let mut prev = None;

    for ep in arc {
        validate_arc_epoch(ep)?;
        let result = classify_epoch(ep, prev, options)?;
        if dual_frequency_reference_usable(&result) {
            prev = Some(PreviousEpoch {
                gf_m: result.gf_m,
                mw_m: result.mw_m,
                gap_time_s: ep.gap_time_s,
                gap_epoch: ep.gap_epoch,
            });
        }
        results.push(result);
    }

    Ok(results)
}

fn dual_frequency_reference_usable(result: &SlipResult) -> bool {
    !result.skipped && (result.gf_m.is_some() || result.mw_m.is_some())
}

/// Single-frequency Hatch carrier-smoothed code on band 1.
///
/// The window is 1 at the first usable epoch, at a slip and at the first
/// usable epoch after one without band-1 code, phase or frequency. It grows
/// by one per epoch up to `hatch_window_cap`; a cap of zero is treated as
/// one. At window `n` the update is Orekit 13.1.10's single-frequency Hatch
/// filter, `(P + (n - 1) (S + (L - L_prev))) / n`, with `L` the band-1 phase
/// in meters and `S` the previous smoothed code. Unlike that filter, the
/// window does not restart where the update departs from the code by more
/// than a threshold.
pub fn smooth_code(
    arc: &[ArcEpoch],
    options: CycleSlipOptions,
    hatch_window_cap: usize,
) -> Result<Vec<SmoothCodeResult>, CarrierPhaseError> {
    let hatch_window_cap = clamp_hatch_window_cap(hatch_window_cap);
    let slips = detect_band1_hatch_slips(arc, options)?;
    let mut results = Vec::with_capacity(arc.len());
    let mut state = None;

    for (ep, slip) in arc.iter().zip(&slips) {
        let (result, next_state) = hatch_epoch(ep, slip, state, hatch_window_cap);
        validate_smooth_code_result(result)?;
        results.push(result);
        state = next_state;
    }

    Ok(results)
}

fn detect_band1_hatch_slips(
    arc: &[ArcEpoch],
    options: CycleSlipOptions,
) -> Result<Vec<SlipResult>, CarrierPhaseError> {
    validate_options(options)?;
    let mut results = Vec::with_capacity(arc.len());
    let mut prev_band1 = None;
    let mut prev_dual = None;

    for ep in arc {
        validate_arc_epoch(ep)?;
        let band1 = classify_single_frequency_hatch_epoch(ep, prev_band1, options);
        let dual = if ep.f2_hz.is_some() {
            Some(classify_epoch(ep, prev_dual, options)?)
        } else {
            None
        };

        let result = match dual.as_ref() {
            Some(dual) if !band1.skipped => combine_band1_hatch_slip(&band1, dual),
            _ => band1,
        };

        if band1_hatch_usable(ep) {
            prev_band1 = Some(PreviousEpoch {
                gf_m: None,
                mw_m: None,
                gap_time_s: ep.gap_time_s,
                gap_epoch: ep.gap_epoch,
            });
        }
        if let Some(dual) = dual {
            if dual_frequency_reference_usable(&dual) {
                prev_dual = Some(PreviousEpoch {
                    gf_m: dual.gf_m,
                    mw_m: dual.mw_m,
                    gap_time_s: ep.gap_time_s,
                    gap_epoch: ep.gap_epoch,
                });
            }
        }
        results.push(result);
    }

    Ok(results)
}

fn combine_band1_hatch_slip(band1: &SlipResult, dual: &SlipResult) -> SlipResult {
    let mut reasons = Vec::new();
    if dual.reasons.contains(&SlipReason::Lli) || band1.reasons.contains(&SlipReason::Lli) {
        reasons.push(SlipReason::Lli);
    }
    if band1.reasons.contains(&SlipReason::DataGap) {
        reasons.push(SlipReason::DataGap);
    }
    if dual.reasons.contains(&SlipReason::GeometryFree) {
        reasons.push(SlipReason::GeometryFree);
    }
    if dual.reasons.contains(&SlipReason::MelbourneWubbena) {
        reasons.push(SlipReason::MelbourneWubbena);
    }

    SlipResult {
        slip: !reasons.is_empty(),
        reasons,
        gf_m: dual.gf_m,
        mw_m: dual.mw_m,
        skipped: false,
    }
}

/// Dual-frequency ionosphere-free Hatch carrier-smoothed code.
///
/// The ionosphere-free code and phase are formed separately and smoothed
/// with the update and window of [`smooth_code`]. An epoch without both bands
/// has no output and the next usable epoch starts a new window.
pub fn smooth_iono_free_code(
    arc: &[ArcEpoch],
    options: CycleSlipOptions,
    hatch_window_cap: usize,
) -> Result<Vec<IonoFreeSmoothResult>, CarrierPhaseError> {
    let hatch_window_cap = clamp_hatch_window_cap(hatch_window_cap);
    let slips = detect_cycle_slips(arc, options)?;
    let mut results = Vec::with_capacity(arc.len());
    let mut state = None;

    for (ep, slip) in arc.iter().zip(&slips) {
        let (result, next_state) = iono_free_hatch_epoch(ep, slip, state, hatch_window_cap)?;
        validate_iono_free_smooth_result(result)?;
        results.push(result);
        state = next_state;
    }

    Ok(results)
}

#[derive(Debug, Clone, Copy)]
struct PreviousEpoch {
    gf_m: Option<f64>,
    mw_m: Option<f64>,
    gap_time_s: Option<f64>,
    gap_epoch: Option<ExactEpoch>,
}

fn classify_epoch(
    ep: &ArcEpoch,
    prev: Option<PreviousEpoch>,
    options: CycleSlipOptions,
) -> Result<SlipResult, CarrierPhaseError> {
    let (Some(f1), Some(f2)) = (ep.f1_hz, ep.f2_hz) else {
        return Ok(SlipResult {
            slip: false,
            reasons: Vec::new(),
            gf_m: None,
            mw_m: None,
            skipped: true,
        });
    };

    let gf = current_gf(ep.phi1_cycles, ep.phi2_cycles, f1, f2)?;
    let mw = current_mw(ep.phi1_cycles, ep.phi2_cycles, ep.p1_m, ep.p2_m, f1, f2)?;

    let mut reasons = Vec::new();
    if loss_of_lock(ep) {
        reasons.push(SlipReason::Lli);
    }
    if gap_reason(ep, prev, options.min_arc_gap_s) {
        reasons.push(SlipReason::DataGap);
    }
    if gf_reason(gf, prev, options.gf_threshold_m) {
        reasons.push(SlipReason::GeometryFree);
    }
    if mw_reason(mw, prev, f1, f2, options.mw_threshold_cycles) {
        reasons.push(SlipReason::MelbourneWubbena);
    }

    Ok(SlipResult {
        slip: !reasons.is_empty(),
        reasons,
        gf_m: gf,
        mw_m: mw,
        skipped: false,
    })
}

fn classify_single_frequency_hatch_epoch(
    ep: &ArcEpoch,
    prev: Option<PreviousEpoch>,
    options: CycleSlipOptions,
) -> SlipResult {
    if !band1_hatch_usable(ep) {
        return SlipResult {
            slip: false,
            reasons: Vec::new(),
            gf_m: None,
            mw_m: None,
            skipped: true,
        };
    }

    let mut reasons = Vec::new();
    if lli_set(ep.lli1) {
        reasons.push(SlipReason::Lli);
    }
    if gap_reason(ep, prev, options.min_arc_gap_s) {
        reasons.push(SlipReason::DataGap);
    }

    SlipResult {
        slip: !reasons.is_empty(),
        reasons,
        gf_m: None,
        mw_m: None,
        skipped: false,
    }
}

fn band1_hatch_usable(ep: &ArcEpoch) -> bool {
    ep.f1_hz.is_some() && ep.p1_m.is_some() && ep.phi1_cycles.is_some()
}

fn current_gf(
    phi1: Option<f64>,
    phi2: Option<f64>,
    f1: f64,
    f2: f64,
) -> Result<Option<f64>, CarrierPhaseError> {
    let (Some(phi1), Some(phi2)) = (phi1, phi2) else {
        return Ok(None);
    };
    let gf = (phi1 / f1 - phi2 / f2) * C_M_S;
    let gf = if gf.is_finite() {
        gf
    } else {
        use num_rational::BigRational;
        use num_traits::ToPrimitive;

        // An error in either quotient can push the product past MAX even
        // with unbounded exponents. Keep both ratios exact through the product.
        let exact = |x| BigRational::from_float(x).expect("validated finite input");
        ((exact(phi1) / exact(f1) - exact(phi2) / exact(f2)) * exact(C_M_S))
            .to_f64()
            .ok_or(CarrierPhaseError::InvalidObservation)?
    };
    validate_observation(gf, "geometry_free_m").map(Some)
}

fn current_mw(
    phi1: Option<f64>,
    phi2: Option<f64>,
    p1: Option<f64>,
    p2: Option<f64>,
    f1: f64,
    f2: f64,
) -> Result<Option<f64>, CarrierPhaseError> {
    let (Some(phi1), Some(phi2), Some(p1), Some(p2)) = (phi1, phi2, p1, p2) else {
        return Ok(None);
    };
    melbourne_wubbena(phi1, phi2, p1, p2, f1, f2).map(Some)
}

fn gf_reason(gf: Option<f64>, prev: Option<PreviousEpoch>, threshold_m: f64) -> bool {
    match (gf, prev.and_then(|p| p.gf_m)) {
        (Some(gf), Some(prev_gf)) => (gf - prev_gf).abs() > threshold_m,
        _ => false,
    }
}

fn mw_reason(
    mw: Option<f64>,
    prev: Option<PreviousEpoch>,
    f1: f64,
    f2: f64,
    threshold_cycles: f64,
) -> bool {
    let (Some(mw), Some(prev_mw), Ok(lambda_wl)) =
        (mw, prev.and_then(|p| p.mw_m), wide_lane_wavelength(f1, f2))
    else {
        return false;
    };
    mw_step_exceeds(mw, prev_mw, lambda_wl, threshold_cycles)
}

pub(crate) fn mw_step_exceeds(
    current_m: f64,
    previous_m: f64,
    wavelength_m: f64,
    threshold_cycles: f64,
) -> bool {
    let step_m = current_m - previous_m;
    let cycles = if step_m.is_finite() {
        step_m / wavelength_m
    } else {
        use crate::astro::math::ad::ScaledF64;
        ScaledF64::from_f64(current_m)
            .sub(ScaledF64::from_f64(previous_m))
            .div(ScaledF64::from_f64(wavelength_m))
            .to_f64()
    };
    cycles.abs() > threshold_cycles
}

fn gap_reason(ep: &ArcEpoch, prev: Option<PreviousEpoch>, min_arc_gap_s: f64) -> bool {
    let Some(prev) = prev else {
        return false;
    };
    if let (Some(epoch), Some(prev_epoch)) = (ep.gap_epoch, prev.gap_epoch) {
        return epoch.interval_exceeds(prev_epoch, min_arc_gap_s);
    }
    match (ep.gap_time_s, prev.gap_time_s) {
        (Some(time_s), Some(prev_time_s)) => (time_s - prev_time_s).abs() > min_arc_gap_s,
        _ => false,
    }
}

fn loss_of_lock(ep: &ArcEpoch) -> bool {
    lli_set(ep.lli1) || lli_set(ep.lli2)
}

fn lli_set(lli: Option<i64>) -> bool {
    lli.is_some_and(|value| (value & 1) == 1)
}

#[derive(Debug, Clone, Copy)]
struct HatchState {
    p_smooth_m: f64,
    l1_m: Option<f64>,
    phi1_cycles: f64,
    f1_hz: f64,
    window: usize,
}

fn hatch_epoch(
    ep: &ArcEpoch,
    slip: &SlipResult,
    state: Option<HatchState>,
    cap: usize,
) -> (SmoothCodeResult, Option<HatchState>) {
    if slip.skipped || !band1_hatch_usable(ep) {
        return (
            SmoothCodeResult {
                p_smooth_m: None,
                window: 0,
                reset: false,
            },
            None,
        );
    }

    let (Some(f1), Some(p1), Some(phi1)) = (ep.f1_hz, ep.p1_m, ep.phi1_cycles) else {
        unreachable!("presence checked above")
    };
    let l1_m = phase_meters(phi1, f1).ok();
    do_hatch(p1, l1_m, phi1, f1, slip.slip, state, cap)
}

fn do_hatch(
    p1_m: f64,
    l1_m: Option<f64>,
    phi1_cycles: f64,
    f1_hz: f64,
    slip: bool,
    state: Option<HatchState>,
    cap: usize,
) -> (SmoothCodeResult, Option<HatchState>) {
    if slip || state.is_none() {
        let result = SmoothCodeResult {
            p_smooth_m: Some(p1_m),
            window: 1,
            reset: state.is_some() && slip,
        };
        let next = HatchState {
            p_smooth_m: p1_m,
            l1_m,
            phi1_cycles,
            f1_hz,
            window: 1,
        };
        return (result, Some(next));
    }

    let state = state.expect("checked above");
    let window = (state.window + 1).min(cap);
    let n = window as f64;
    let p_smooth_m = match (l1_m, state.l1_m) {
        (Some(l1), Some(prev_l1)) => hatch_mean(p1_m, l1, state.p_smooth_m, prev_l1, n),
        _ => hatch_mean_exact_phases(
            p1_m,
            phi1_cycles,
            f1_hz,
            state.p_smooth_m,
            state.phi1_cycles,
            state.f1_hz,
            n,
        ),
    };
    let result = SmoothCodeResult {
        p_smooth_m: Some(p_smooth_m),
        window,
        reset: false,
    };
    let next = HatchState {
        p_smooth_m,
        l1_m,
        phi1_cycles,
        f1_hz,
        window,
    };
    (result, Some(next))
}

/// Evaluate the Hatch update with exact rational carrier-phase differences when
/// either endpoint's `L = c / f * phi` overflows binary64.
fn hatch_mean_exact_phases(
    code: f64,
    phi1: f64,
    f1: f64,
    previous_code: f64,
    previous_phi1: f64,
    previous_f1: f64,
    n: f64,
) -> f64 {
    if n == 1.0 {
        return code;
    }
    let exact = || {
        let r = BigRational::from_float;
        let phase = exact_phase(phi1, f1)?;
        let previous_phase = exact_phase(previous_phi1, previous_f1)?;
        let propagated = r(previous_code)? + (phase - previous_phase);
        ((r(code)? + r(n - 1.0)? * propagated) / r(n)?).to_f64()
    };
    exact().unwrap_or(f64::INFINITY)
}

/// Orekit's Hatch update divides the combined numerator once. If an
/// intermediate overflows, evaluate the same quotient exactly before
/// converting the result to binary64.
fn hatch_mean(code: f64, phase: f64, previous_code: f64, previous_phase: f64, n: f64) -> f64 {
    let ordinary = (code + (n - 1.0) * (previous_code + (phase - previous_phase))) / n;
    if ordinary.is_finite() {
        return ordinary;
    }
    if n == 1.0 {
        return code;
    }
    let exact = || {
        let r = BigRational::from_float;
        let propagated = r(previous_code)? + r(phase)? - r(previous_phase)?;
        ((r(code)? + r(n - 1.0)? * propagated) / r(n)?).to_f64()
    };
    exact().unwrap_or(ordinary)
}

#[derive(Debug, Clone, Copy)]
struct IonoFreeHatchState {
    p_smooth_m: f64,
    l_if_m: f64,
    window: usize,
}

fn iono_free_hatch_epoch(
    ep: &ArcEpoch,
    slip: &SlipResult,
    state: Option<IonoFreeHatchState>,
    cap: usize,
) -> Result<(IonoFreeSmoothResult, Option<IonoFreeHatchState>), CarrierPhaseError> {
    let Some((p_if_m, l_if_m)) = current_iono_free_code_phase(ep)? else {
        return Ok((
            IonoFreeSmoothResult {
                p_smooth_m: None,
                p_if_m: None,
                l_if_m: None,
                window: 0,
                reset: false,
            },
            None,
        ));
    };

    Ok(do_iono_free_hatch(p_if_m, l_if_m, slip.slip, state, cap))
}

fn current_iono_free_code_phase(ep: &ArcEpoch) -> Result<Option<(f64, f64)>, CarrierPhaseError> {
    let (Some(f1), Some(f2), Some(p1), Some(p2), Some(phi1), Some(phi2)) = (
        ep.f1_hz,
        ep.f2_hz,
        ep.p1_m,
        ep.p2_m,
        ep.phi1_cycles,
        ep.phi2_cycles,
    ) else {
        return Ok(None);
    };

    let p_if = combinations::ionosphere_free(p1, p2, f1, f2).map_err(map_combination_error)?;
    let l_if = combinations::ionosphere_free_phase_cycles(phi1, phi2, f1, f2)
        .map_err(map_combination_error)?;
    Ok(Some((p_if, l_if)))
}

fn map_combination_error(error: combinations::IonosphereFreeError) -> CarrierPhaseError {
    match error {
        combinations::IonosphereFreeError::EqualFrequencies => CarrierPhaseError::EqualFrequencies,
        combinations::IonosphereFreeError::InvalidFrequency => CarrierPhaseError::InvalidFrequency,
        combinations::IonosphereFreeError::InvalidObservation => {
            CarrierPhaseError::InvalidObservation
        }
        combinations::IonosphereFreeError::UnknownSystem(_)
        | combinations::IonosphereFreeError::UnknownBand { .. } => {
            CarrierPhaseError::InvalidFrequency
        }
    }
}

fn validate_smooth_code_result(result: SmoothCodeResult) -> Result<(), CarrierPhaseError> {
    validate_optional_observation(result.p_smooth_m, "p_smooth_m")
}

fn validate_iono_free_smooth_result(result: IonoFreeSmoothResult) -> Result<(), CarrierPhaseError> {
    validate_optional_observation(result.p_smooth_m, "p_smooth_m")?;
    validate_optional_observation(result.p_if_m, "p_if_m")?;
    validate_optional_observation(result.l_if_m, "l_if_m")
}

fn do_iono_free_hatch(
    p_if_m: f64,
    l_if_m: f64,
    slip: bool,
    state: Option<IonoFreeHatchState>,
    cap: usize,
) -> (IonoFreeSmoothResult, Option<IonoFreeHatchState>) {
    if slip || state.is_none() {
        let result = IonoFreeSmoothResult {
            p_smooth_m: Some(p_if_m),
            p_if_m: Some(p_if_m),
            l_if_m: Some(l_if_m),
            window: 1,
            reset: state.is_some() && slip,
        };
        let next = IonoFreeHatchState {
            p_smooth_m: p_if_m,
            l_if_m,
            window: 1,
        };
        return (result, Some(next));
    }

    let state = state.expect("checked above");
    let window = (state.window + 1).min(cap);
    let n = window as f64;
    let p_smooth_m = hatch_mean(p_if_m, l_if_m, state.p_smooth_m, state.l_if_m, n);
    let result = IonoFreeSmoothResult {
        p_smooth_m: Some(p_smooth_m),
        p_if_m: Some(p_if_m),
        l_if_m: Some(l_if_m),
        window,
        reset: false,
    };
    let next = IonoFreeHatchState {
        p_smooth_m,
        l_if_m,
        window,
    };
    (result, Some(next))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn carrier_measurements_match_orekit_and_rtklib() {
        use crate::measurement_oracle::{fixture, numbers};

        let fixture = fixture();
        let cases = fixture["measurements"]["combinations"].as_array().unwrap();
        let orekit = fixture["carrier"].as_array().unwrap();
        assert_eq!(cases.len(), orekit.len());
        for (case, orekit) in cases.iter().zip(orekit) {
            let [l1, l2] = numbers(&case["cycles"]);
            let [p1, p2] = numbers(&case["code_m"]);
            let [f1, f2] = numbers(&case["frequencies"]);
            let [phase1, phase2, wide_frequency, wavelength, narrow_frequency, _] = numbers(orekit);
            let [gf, mw, narrow, _, _] = numbers(&case["ppp_gf_mw_narrow_if_phase_code"]);
            let [cmc, _, _] = numbers(&case["rtk_cmc_if_phase_code"]);
            let [meter_difference, wide_cycles] = numbers(&case["composed_gf_m_wide_lane_cycles"]);
            assert_eq!(phase_meters(l1, f1).unwrap().to_bits(), phase1.to_bits());
            assert_eq!(phase_meters(l2, f2).unwrap().to_bits(), phase2.to_bits());
            assert_eq!(
                code_minus_carrier(p1, l1, f1).unwrap().to_bits(),
                cmc.to_bits()
            );
            // mpmath composition of the two Orekit Hatch phases.
            assert_eq!(
                geometry_free(phase1, phase2).unwrap().to_bits(),
                meter_difference.to_bits()
            );
            assert_eq!(
                current_gf(Some(l1), Some(l2), f1, f2)
                    .unwrap()
                    .unwrap()
                    .to_bits(),
                gf.to_bits()
            );
            assert_eq!((f1 - f2).to_bits(), wide_frequency.to_bits());
            assert_eq!((f1 + f2).to_bits(), narrow_frequency.to_bits());
            assert_eq!(
                wide_lane_wavelength(f1, f2).unwrap().to_bits(),
                wavelength.to_bits()
            );
            assert_eq!(
                narrow_lane_code(p1, p2, f1, f2).unwrap().to_bits(),
                narrow.to_bits()
            );
            assert_eq!(
                melbourne_wubbena(l1, l2, p1, p2, f1, f2).unwrap().to_bits(),
                mw.to_bits()
            );
            // mpmath composition of RTKLIB meters and the signed Orekit wavelength.
            assert_eq!(
                wide_lane_cycles(l1, l2, p1, p2, f1, f2).unwrap().to_bits(),
                wide_cycles.to_bits()
            );
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn cycle_slip_decisions_match_rtklib_at_common_thresholds() {
        assert_slips_match_rtklib(0..11);
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn geometry_free_slip_at_the_reference_boundary() {
        assert_slips_match_rtklib(11..12);
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn melbourne_wubbena_slip_at_the_reference_boundary() {
        assert_slips_match_rtklib(12..13);
    }

    #[test]
    fn public_lli_uses_bit_zero_on_either_band_even_without_phase() {
        let mut sample = oracle_arc()[0];
        for (lli, expected) in [(1, true), (2, false), (3, true)] {
            for first in [true, false] {
                sample.lli1 = first.then_some(lli);
                sample.lli2 = (!first).then_some(lli);
                let mut missing = sample;
                if first {
                    missing.phi1_cycles = None;
                } else {
                    missing.phi2_cycles = None;
                }
                let results =
                    detect_cycle_slips(&[sample, missing], CycleSlipOptions::default()).unwrap();
                for result in results {
                    assert_eq!(result.reasons.contains(&SlipReason::Lli), expected);
                    assert!(!result.skipped);
                }
            }
        }
    }

    #[test]
    fn geometry_free_recovers_a_finite_difference_at_the_range_limit() {
        // Regression lock for c (L1/f1 - L2/f2) at the largest finite binary64 value.
        let first = f64::from_bits(0x7fe5_4d1b_1790_3cde);
        let second = f64::from_bits(0xff86_83fc_d10f_b909);
        let gf = current_gf(Some(first), Some(second), 200_000_000.0, 1_500_000_000.0);
        assert_eq!(gf.unwrap().unwrap().to_bits(), f64::MAX.to_bits());
    }

    #[test]
    fn mw_recovery_distinguishes_finite_and_overflowing_values() {
        let finite = f64::from_bits(0x7fc5_d6cf_cf8f_1755);
        let overflowing = f64::from_bits(0x7fdc_2df3_5e66_0d98);
        // Regression lock for c (L1 - 1) / (f1 - f2) - 1 near MAX.
        assert_eq!(
            [
                melbourne_wubbena(finite, 1.0, 1.0, 1.0, 1_227_600_000.0, 1_176_450_000.0),
                melbourne_wubbena(overflowing, 1.0, 1.0, 1.0, 1_500_000_000.0, 1_368_000_000.0),
            ]
            .map(|result| result.map(f64::to_bits)),
            [
                Ok(f64::MAX.to_bits()),
                Err(CarrierPhaseError::InvalidObservation)
            ]
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn mw_slip_gate_survives_an_overflowing_meter_step() {
        let arc = [-1.0, 1.0].map(|sign| ArcEpoch {
            f1_hz: Some(C_M_S / 2.0),
            f2_hz: Some(f64::MIN_POSITIVE),
            p1_m: Some(1.0),
            p2_m: Some(1.0),
            phi1_cycles: Some(sign * 2.0_f64.powi(1022)),
            phi2_cycles: Some(sign * 2.0 / C_M_S),
            lli1: None,
            lli2: None,
            gap_time_s: None,
            gap_epoch: None,
        });
        let k = 2.0_f64.powi(1023);
        for (gate, slip) in [(k, false), (k.next_down(), true)] {
            let slips = detect_cycle_slips(
                &arc,
                CycleSlipOptions {
                    gf_threshold_m: f64::MAX,
                    mw_threshold_cycles: gate,
                    ..CycleSlipOptions::default()
                },
            )
            .unwrap();
            assert_eq!(slips[0].mw_m.unwrap().to_bits(), (-k).to_bits());
            assert_eq!(slips[1].mw_m.unwrap().to_bits(), k.to_bits());
            assert_eq!(
                slips[1].reasons.contains(&SlipReason::MelbourneWubbena),
                slip
            );
        }
    }

    #[test]
    fn loss_of_lock_and_other_reasons_keep_their_order() {
        let arc = oracle_arc();
        let before = arc[3];
        let mut after = arc[4];
        after.gap_time_s = Some(400.0);
        after.lli1 = Some(3);
        let options = CycleSlipOptions::default();
        let slips = detect_cycle_slips(&[before, after], options).unwrap();
        assert_eq!(
            slips[1].reasons,
            [
                SlipReason::Lli,
                SlipReason::DataGap,
                SlipReason::GeometryFree,
                SlipReason::MelbourneWubbena,
            ]
        );
        after.phi1_cycles = None;
        after.lli1 = Some(1);
        let slips = detect_cycle_slips(&[before, after], options).unwrap();
        assert_eq!(slips[1].reasons, [SlipReason::Lli, SlipReason::DataGap]);
        assert!(!slips[1].skipped);
    }

    #[cfg(sidereon_repo_tests)]
    fn assert_slips_match_rtklib(range: core::ops::Range<usize>) {
        use crate::measurement_oracle::{fixture, number, numbers};

        let fixture = fixture();
        let cases = &fixture["measurements"];
        let base = &cases["combinations"][0];
        let [f1, f2] = numbers(&base["frequencies"]);
        let arc_epoch = |case: &serde_json::Value, t, lli1, lli2| {
            let [phi1, phi2] = numbers(&case["cycles"]);
            let [p1, p2] = numbers(&case["code_m"]);
            ArcEpoch {
                phi1_cycles: (phi1 != 0.0).then_some(phi1),
                phi2_cycles: (phi2 != 0.0).then_some(phi2),
                p1_m: Some(p1),
                p2_m: Some(p2),
                f1_hz: Some(f1),
                f2_hz: Some(f2),
                lli1,
                lli2,
                gap_time_s: Some(t),
                gap_epoch: None,
            }
        };
        for i in range {
            let case = &cases["slips"][i];
            let baseline = arc_epoch(
                &cases["combinations"][case["baseline"].as_u64().unwrap() as usize],
                0.0,
                None,
                None,
            );
            let options = CycleSlipOptions {
                gf_threshold_m: number(&case["gf_threshold_m"]),
                mw_threshold_cycles: 10.0 / wide_lane_wavelength(f1, f2).unwrap(),
                ..CycleSlipOptions::default()
            };
            let current = arc_epoch(case, 1.0, case["lli"][0].as_i64(), case["lli"][1].as_i64());
            let results = detect_cycle_slips(&[baseline, current], options).unwrap();
            let base_index = case["baseline"].as_u64().unwrap() as usize;
            let [gf, mw, _, _, _] =
                numbers(&cases["combinations"][base_index]["ppp_gf_mw_narrow_if_phase_code"]);
            assert_eq!(b(results[0].gf_m), Some(gf.to_bits()));
            assert_eq!(b(results[0].mw_m), Some(mw.to_bits()));
            if i == 4 {
                // This code step exceeds four wide-lane cycles but stays below 10 m.
                let default =
                    detect_cycle_slips(&[baseline, current], CycleSlipOptions::default()).unwrap();
                assert_eq!(default[1].reasons, [SlipReason::MelbourneWubbena]);
            }
            let flags = case["flags"].as_i64().unwrap();
            if i == 2 {
                // demo5 PPP treats LLI 2 as a slip. The public detector
                // checks bit 0, independent of half-cycle ambiguity.
                assert_eq!(current.lli1, Some(2));
                assert_eq!(flags, 1);
                assert!(!results[1].slip);
                continue;
            }
            let expected: Vec<_> = [
                (1, SlipReason::Lli),
                (2, SlipReason::GeometryFree),
                (4, SlipReason::MelbourneWubbena),
            ]
            .into_iter()
            .filter_map(|(bit, reason)| (flags & bit != 0).then_some(reason))
            .collect();
            assert!(!results[0].slip);
            assert_eq!(results[1].slip, flags != 0);
            assert_eq!(results[1].reasons, expected, "case {i}");
        }
    }

    fn f(bits: u64) -> f64 {
        f64::from_bits(bits)
    }

    fn b(value: Option<f64>) -> Option<u64> {
        value.map(f64::to_bits)
    }

    fn oracle_arc() -> Vec<ArcEpoch> {
        let rows = [
            (
                0_u64,
                0x419ad7697cf35157,
                0x4194f2cad78dd8ca,
                0x4174689c023d70a4,
                0x4174689bfd06a506,
                0,
                0,
                Some(0x41d779c018000000),
                Some(0x41d24aec20000000),
            ),
            (
                1,
                0x419ad771514355cd,
                0x4194f2d0f16095a4,
                0x417468a1f420c49c,
                0x417468a1f5c5f3ee,
                0,
                0,
                Some(0x41d779c018000000),
                Some(0x41d24aec20000000),
            ),
            (
                2,
                0x419ad779344a2977,
                0x4194f2d716aa7f95,
                0x417468a7f9374bc6,
                0x417468a7f499bdb8,
                0,
                0,
                Some(0x41d779c018000000),
                Some(0x41d24aec20000000),
            ),
            (
                3,
                0x419ad7812607cc59,
                0x4194f2dd476b96a2,
                0x417468adffe76c8b,
                0x417468ae036d8781,
                0,
                0,
                Some(0x41d779c018000000),
                Some(0x41d24aec20000000),
            ),
            (
                4,
                0x419ad7893e7c3e72,
                0x4194f2e383a3dac9,
                0x417468b41a45a1cb,
                0x417468b41574847e,
                0,
                0,
                Some(0x41d779c018000000),
                Some(0x41d24aec20000000),
            ),
            (
                5,
                0x419ad7914da77fc0,
                0x4194f2e9cb534c08,
                0x417468ba38a3d70a,
                0x417468ba3ba4773d,
                0,
                0,
                Some(0x41d779c018000000),
                Some(0x41d24aec20000000),
            ),
            (
                6,
                0x419ad7996b899045,
                0x4194f2f01e79ea62,
                0x417468c06ad91687,
                0x417468c066ca2c8c,
                0,
                1,
                Some(0x41d779c018000000),
                Some(0x41d24aec20000000),
            ),
            (
                7,
                0x419ad7a198226fff,
                0x4194f2f67d17b5d4,
                0x417468c6a06a7ef9,
                0x417468c6a2bcaea7,
                0,
                0,
                Some(0x41d779c018000000),
                Some(0x41d24aec20000000),
            ),
            (
                8,
                0x419ad7a9d3721ef1,
                0x4194f2fce72cae62,
                0x417468cce5d2f1a9,
                0x417468cce471c01e,
                0,
                0,
                None,
                Some(0x41d24aec20000000),
            ),
        ];

        rows.into_iter()
            .map(|(epoch, phi1, phi2, p1, p2, lli1, lli2, f1, f2)| ArcEpoch {
                phi1_cycles: Some(f(phi1)),
                phi2_cycles: Some(f(phi2)),
                p1_m: Some(f(p1)),
                p2_m: Some(f(p2)),
                lli1: Some(lli1),
                lli2: Some(lli2),
                f1_hz: f1.map(f),
                f2_hz: f2.map(f),
                gap_time_s: Some(epoch as f64),
                gap_epoch: None,
            })
            .collect()
    }

    #[test]
    fn scalar_combinations_regression_bits() {
        let f1 = f(0x41d779c018000000);
        let f2 = f(0x41d24aec20000000);

        assert_eq!(
            phase_meters(123_456_789.25, f1).unwrap().to_bits(),
            0x4176679b5dbb7fd0
        );
        assert_eq!(
            code_minus_carrier(23_000_010.25, 123_456_789.25, f1)
                .unwrap()
                .to_bits(),
            0xc11e17ae6edff400
        );
        assert_eq!(
            geometry_free(100.0, 60.0).unwrap().to_bits(),
            0x4044000000000000
        );
        assert_eq!(
            wide_lane_wavelength(f1, f2).unwrap().to_bits(),
            0x3feb94d5e5a6844d
        );
        assert_eq!(
            narrow_lane_code(10.0, 12.0, f1, f2).unwrap().to_bits(),
            0x4025c077975b8fe2
        );
        assert_eq!(
            melbourne_wubbena(5.0, 3.0, 10.0, 12.0, f1, f2)
                .unwrap()
                .to_bits(),
            0xc0224ddcdaa6bf58
        );
    }

    #[test]
    fn narrow_lane_keeps_zero_from_finite_products() {
        let f1 = crate::constants::F_L1_HZ;
        let f2 = crate::constants::F_L2_HZ;
        // Regression lock for cancellation of the two binary64 code products.
        assert_eq!(
            narrow_lane_code(77.0, -98.81666666666666, f1, f2)
                .unwrap()
                .to_bits(),
            0
        );
    }

    #[test]
    fn wide_lane_keeps_phase_bits_with_zero_narrow_lane() {
        let f1 = crate::constants::F_L1_HZ;
        let f2 = crate::constants::F_L2_HZ;
        // Regression lock for the metre phase divided by the binary64
        // wavelength, with 60*f1 - 77*f2 equal to zero.
        assert_eq!(
            wide_lane_cycles(100_000_000.0, 80_000_000.0, 60.0, -77.0, f1, f2)
                .unwrap()
                .to_bits(),
            0x4173_12d0_0000_0001
        );
    }

    #[test]
    fn narrow_lane_stays_between_adjacent_codes() {
        // Regression lock for the weighted mean. The smaller code has
        // less than half the weight.
        assert_eq!(
            narrow_lane_code(f64::MAX, f64::MAX.next_down(), 1e308, 1e305)
                .unwrap()
                .to_bits(),
            f64::MAX.to_bits()
        );
    }

    #[test]
    fn wide_lane_keeps_a_subnormal_code_contribution() {
        // mpmath 1.4.1 on the binary64 inputs. Exact products and a
        // single division bound the error by half an ulp.
        assert_eq!(
            wide_lane_cycles(0.0, 0.0, 0.0, 1e-100, 1e308, 1.0)
                .unwrap()
                .to_bits(),
            0xa969_1186_d177_f324
        );
    }

    #[test]
    fn slip_detection_cancels_equal_out_of_range_phases() {
        let epoch = ArcEpoch {
            phi1_cycles: Some(2e301),
            phi2_cycles: Some(1e301),
            p1_m: None,
            p2_m: None,
            lli1: None,
            lli2: None,
            f1_hz: Some(2.0),
            f2_hz: Some(1.0),
            gap_time_s: None,
            gap_epoch: None,
        };
        let results = detect_cycle_slips(&[epoch], CycleSlipOptions::default()).unwrap();
        // Regression lock for zero geometry-free difference between equal phases.
        assert_eq!(results[0].gf_m.unwrap().to_bits(), 0);
        assert!(!results[0].slip);
    }

    #[test]
    fn slip_threshold_uses_the_representable_wide_lane_step() {
        let arc = [1e308, -1e308].map(|code| ArcEpoch {
            phi1_cycles: Some(0.0),
            phi2_cycles: Some(0.0),
            p1_m: Some(code),
            p2_m: Some(code),
            lli1: None,
            lli2: None,
            f1_hz: Some(2.0),
            f2_hz: Some(1.0),
            gap_time_s: None,
            gap_epoch: None,
        });
        for (threshold, slips) in [(1e300, false), (6e299, true)] {
            let options = CycleSlipOptions {
                mw_threshold_cycles: threshold,
                ..Default::default()
            };
            // Regression lock for a step of 2e308 / c, between the two thresholds.
            assert_eq!(detect_cycle_slips(&arc, options).unwrap()[1].slip, slips);
        }
    }

    #[test]
    fn hatch_averages_keep_a_representable_propagated_code() {
        let arc = [(1.1e308, 0.0), (8e307, 8e307)].map(|(code, phase)| ArcEpoch {
            phi1_cycles: Some(2.0 * phase),
            phi2_cycles: Some(phase),
            p1_m: Some(code),
            p2_m: Some(code),
            lli1: None,
            lli2: None,
            f1_hz: Some(2.0 * C_M_S),
            f2_hz: Some(C_M_S),
            gap_time_s: None,
            gap_epoch: None,
        });
        let options = CycleSlipOptions {
            mw_threshold_cycles: f64::MAX,
            ..Default::default()
        };
        // Regression lock for the single-band weighted sum, 1.1e308 / 2 + 8e307.
        let expected = 1.35e308_f64.to_bits();
        assert_eq!(
            smooth_code(&arc, options, 10).unwrap()[1]
                .p_smooth_m
                .unwrap()
                .to_bits(),
            expected
        );
        assert_eq!(
            smooth_iono_free_code(&arc, options, 10).unwrap()[1]
                .p_smooth_m
                .unwrap()
                .to_bits(),
            // Regression lock for (previous code + current code + phase step) / 2.
            // The finite IF code products with coefficients 4/3 and -1/3 give
            // 1.1e308 and 8e307.next_down(). The phase step is 8e307. Their
            // weighted sum is three quarters of an ulp above 0x7fe8_07e2_5b31_820a.
            0x7fe8_07e2_5b31_820b
        );
    }

    #[test]
    fn wide_lane_cycles_keep_a_phase_below_one_metre_ulp() {
        // Regression lock for the phase difference. The wavelength cancels
        // exactly with zero codes.
        let cycles = wide_lane_cycles(1e-100, 0.0, 0.0, 0.0, 1e308, 1e307).unwrap();
        assert_eq!(cycles.to_bits(), 1e-100_f64.to_bits());
    }

    #[test]
    fn carrier_combinations_recover_products_and_keep_exact_identities() {
        // Regression lock for equal phase count and frequency. The carrier
        // travels one light-second and equals the code.
        assert_eq!(
            phase_meters(1e-310, 1e-310).unwrap().to_bits(),
            C_M_S.to_bits()
        );
        assert_eq!(
            code_minus_carrier(C_M_S, 1e-310, 1e-310).unwrap().to_bits(),
            0
        );
        let f1 = f(0x41d779c018000000);
        let f2 = f(0x41d24aec20000000);
        let code = 1e300_f64;
        // Regression lock for equal codes and zero phases. The narrow lane
        // equals the code and the Melbourne-Wubbena value is its negative.
        assert_eq!(
            narrow_lane_code(code, code, f1, f2).unwrap().to_bits(),
            code.to_bits()
        );
        assert_eq!(
            melbourne_wubbena(0.0, 0.0, code, code, f1, f2)
                .unwrap()
                .to_bits(),
            (-code).to_bits()
        );
        // Regression lock for conversion using the ordinary wavelength bits.
        let expected = -code / f(0x3feb94d5e5a6844d);
        assert_eq!(
            wide_lane_cycles(0.0, 0.0, code, code, f1, f2)
                .unwrap()
                .to_bits(),
            expected.to_bits()
        );
        assert_eq!(
            melbourne_wubbena(f64::MAX, -f64::MAX, 0.0, 0.0, f1, f2),
            Err(CarrierPhaseError::InvalidObservation),
        );
        // Regression lock for M times (2λ − 1), where the phase alone exceeds
        // range. The wavelength error doubles in 2λ − 1. Converting the result
        // to binary64 and dividing by M add at most one epsilon together.
        let recovered = melbourne_wubbena(f64::MAX, -f64::MAX, f64::MAX, f64::MAX, f1, f2).unwrap();
        let normalized = 2.0 * f(0x3feb94d5e5a6844d) - 1.0;
        assert!((recovered / f64::MAX - normalized).abs() <= 3.0 * f64::EPSILON);

        let arc = [ArcEpoch {
            phi1_cycles: Some(0.0),
            phi2_cycles: Some(0.0),
            p1_m: Some(1e308),
            p2_m: Some(1e308),
            f1_hz: Some(f1),
            f2_hz: Some(f2),
            lli1: None,
            lli2: None,
            gap_time_s: None,
            gap_epoch: None,
        }];
        let smoothed = smooth_iono_free_code(&arc, CycleSlipOptions::default(), 10).unwrap();
        // Regression lock for the first Hatch sample with equal codes and zero phases.
        assert_eq!(smoothed[0].p_if_m.unwrap().to_bits(), 1e308_f64.to_bits());
        assert_eq!(smoothed[0].l_if_m.unwrap().to_bits(), 0);
    }

    #[test]
    fn invalid_frequency_modes_are_tagged() {
        let f1 = f(0x41d779c018000000);
        let f2 = f(0x41d24aec20000000);
        assert_eq!(
            phase_meters(100.0, 0.0),
            Err(CarrierPhaseError::InvalidFrequency)
        );
        assert_eq!(
            phase_meters(100.0, f64::NAN),
            Err(CarrierPhaseError::InvalidFrequency)
        );
        assert_eq!(
            phase_meters(100.0, f64::INFINITY),
            Err(CarrierPhaseError::InvalidFrequency)
        );
        assert_eq!(
            wide_lane_wavelength(f1, f1),
            Err(CarrierPhaseError::EqualFrequencies)
        );
        assert_eq!(
            wide_lane_wavelength(f1, f64::INFINITY),
            Err(CarrierPhaseError::InvalidFrequency)
        );
        assert_eq!(
            narrow_lane_code(10.0, 12.0, f1, -f2),
            Err(CarrierPhaseError::InvalidFrequency)
        );
        assert_eq!(
            melbourne_wubbena(1.0, 2.0, 3.0, 4.0, f1, f1),
            Err(CarrierPhaseError::EqualFrequencies)
        );
    }

    #[test]
    fn invalid_observations_and_thresholds_are_tagged() {
        let f1 = f(0x41d779c018000000);
        let f2 = f(0x41d24aec20000000);
        assert_eq!(
            phase_meters(f64::NAN, f1),
            Err(CarrierPhaseError::InvalidObservation)
        );
        assert_eq!(
            geometry_free(f64::INFINITY, 1.0),
            Err(CarrierPhaseError::InvalidObservation)
        );
        assert_eq!(
            narrow_lane_code(10.0, f64::NAN, f1, f2),
            Err(CarrierPhaseError::InvalidObservation)
        );
        assert_eq!(
            melbourne_wubbena(f64::NAN, 2.0, 3.0, 4.0, f1, f2),
            Err(CarrierPhaseError::InvalidObservation)
        );
        assert_eq!(
            wide_lane_cycles(1.0, 2.0, f64::INFINITY, 4.0, f1, f2),
            Err(CarrierPhaseError::InvalidObservation)
        );

        let options = CycleSlipOptions {
            gf_threshold_m: f64::NAN,
            ..CycleSlipOptions::default()
        };
        assert_eq!(
            detect_cycle_slips(&oracle_arc(), options),
            Err(CarrierPhaseError::InvalidThreshold)
        );

        let mut arc = oracle_arc();
        arc[0].p1_m = Some(f64::NAN);
        assert_eq!(
            smooth_code(&arc, CycleSlipOptions::default(), 100),
            Err(CarrierPhaseError::InvalidObservation)
        );

        let overflowing_update = [
            ArcEpoch {
                phi1_cycles: Some(0.0),
                phi2_cycles: None,
                p1_m: Some(20_000_000.0),
                p2_m: None,
                lli1: Some(0),
                lli2: None,
                f1_hz: Some(1.0),
                f2_hz: None,
                gap_time_s: Some(0.0),
                gap_epoch: None,
            },
            ArcEpoch {
                phi1_cycles: Some(f64::MAX),
                phi2_cycles: None,
                p1_m: Some(20_000_000.0),
                p2_m: None,
                lli1: Some(0),
                lli2: None,
                f1_hz: Some(1.0),
                f2_hz: None,
                gap_time_s: Some(1.0),
                gap_epoch: None,
            },
        ];
        assert_eq!(
            smooth_code(&overflowing_update, CycleSlipOptions::default(), 10),
            Err(CarrierPhaseError::InvalidObservation)
        );
    }

    #[test]
    fn smooth_code_recovers_finite_output_when_band1_phase_meters_overflows() {
        let ep = |phi1_cycles: f64, p1_m: f64, gap_time_s: f64, lli1: i64| ArcEpoch {
            phi1_cycles: Some(phi1_cycles),
            phi2_cycles: None,
            p1_m: Some(p1_m),
            p2_m: None,
            lli1: Some(lli1),
            lli2: None,
            f1_hz: Some(1.0),
            f2_hz: None,
            gap_time_s: Some(gap_time_s),
            gap_epoch: None,
        };

        // Window n = 1 does not depend on phase in metres.
        let single = [ep(f64::MAX, 20_000_000.0, 0.0, 0)];
        let got_single =
            smooth_code(&single, CycleSlipOptions::default(), 10).expect("window-1 finite");
        assert_eq!(
            got_single,
            vec![SmoothCodeResult {
                p_smooth_m: Some(20_000_000.0),
                window: 1,
                reset: false,
            }]
        );

        // Two epochs with identical overflowing phase have L - L_prev = 0 exact.
        let constant_phase = [
            ep(f64::MAX, 20_000_000.0, 0.0, 0),
            ep(f64::MAX, 20_000_002.0, 1.0, 0),
        ];
        let got_const = smooth_code(&constant_phase, CycleSlipOptions::default(), 10)
            .expect("constant overflowing phase");
        assert_eq!(
            got_const[1].p_smooth_m.unwrap().to_bits(),
            20_000_001.0_f64.to_bits()
        );
        assert_eq!(got_const[1].window, 2);
        assert!(!got_const[1].reset);

        // Nearby overflowing phases with finite exact phase difference.
        let nearby_phase = [
            ep(f64::MAX, 20_000_000.0, 0.0, 0),
            ep(f64::MAX.next_down(), 20_000_000.0, 1.0, 0),
        ];
        let got_nearby = smooth_code(&nearby_phase, CycleSlipOptions::default(), 10)
            .expect("nearby overflowing phases");
        let exact_delta =
            exact_phase(f64::MAX.next_down(), 1.0).unwrap() - exact_phase(f64::MAX, 1.0).unwrap();
        let p = BigRational::from_float(20_000_000.0).unwrap();
        let expected_nearby = ((&p + (&p + exact_delta)) / BigRational::from_float(2.0).unwrap())
            .to_f64()
            .unwrap();
        assert_eq!(
            got_nearby[1].p_smooth_m.unwrap().to_bits(),
            expected_nearby.to_bits()
        );

        // Cap = 1 or a slip resets window to 1 so an overflowing phase change
        // is not multiplied into the output.
        let step_arc = [
            ep(0.0, 20_000_000.0, 0.0, 0),
            ep(f64::MAX, 20_000_005.0, 1.0, 0),
        ];
        let got_cap1 =
            smooth_code(&step_arc, CycleSlipOptions::default(), 1).expect("cap 1 stays finite");
        assert_eq!(
            got_cap1[1].p_smooth_m.unwrap().to_bits(),
            20_000_005.0_f64.to_bits()
        );
        assert_eq!(got_cap1[1].window, 1);

        let slip_arc = [
            ep(0.0, 20_000_000.0, 0.0, 0),
            ep(f64::MAX, 20_000_005.0, 1.0, 1),
        ];
        let got_slip =
            smooth_code(&slip_arc, CycleSlipOptions::default(), 10).expect("slip resets window");
        assert_eq!(
            got_slip[1].p_smooth_m.unwrap().to_bits(),
            20_000_005.0_f64.to_bits()
        );
        assert_eq!(got_slip[1].window, 1);
        assert!(got_slip[1].reset);
    }

    #[test]
    fn cycle_slip_classification_regression_lock() {
        let actual = detect_cycle_slips(&oracle_arc(), CycleSlipOptions::default())
            .expect("valid cycle-slip arc");
        let expected: [&[SlipReason]; 9] = [
            &[],
            &[],
            &[],
            &[],
            &[SlipReason::GeometryFree, SlipReason::MelbourneWubbena],
            &[],
            &[SlipReason::Lli],
            &[],
            &[],
        ];
        assert_eq!(actual.len(), expected.len());
        for (index, (got, reasons)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(got.slip, !reasons.is_empty());
            assert_eq!(got.reasons, reasons);
            assert_eq!(got.skipped, index == 8);
        }
    }

    #[test]
    fn data_gap_uses_previous_usable_epoch() {
        let mut arc = oracle_arc();
        arc.truncate(3);
        arc[1].f1_hz = None;
        arc[1].gap_time_s = Some(1_000.0);
        arc[2].gap_time_s = Some(30.0);

        let actual =
            detect_cycle_slips(&arc, CycleSlipOptions::default()).expect("valid cycle-slip arc");
        assert!(actual[1].skipped);
        assert!(!actual[2].reasons.contains(&SlipReason::DataGap));

        arc[2].gap_time_s = Some(301.0);
        let actual =
            detect_cycle_slips(&arc, CycleSlipOptions::default()).expect("valid cycle-slip arc");
        assert!(actual[2].reasons.contains(&SlipReason::DataGap));
    }

    #[test]
    fn data_gap_between_exact_epochs_is_compared_exactly() {
        use crate::astro::time::{j2000_seconds, ExactEpoch};
        let mut arc = oracle_arc();
        arc.truncate(2);
        let options = CycleSlipOptions {
            min_arc_gap_s: 0.1,
            ..CycleSlipOptions::default()
        };
        for (epoch, second) in arc.iter_mut().zip([0.1, 0.2]) {
            epoch.gap_time_s = Some(j2000_seconds(2026, 9, 23, 6, 30, second));
            epoch.gap_epoch = ExactEpoch::from_civil(2026, 9, 23, 6, 30, second);
        }
        // Labels a tenth apart are not more than a tenth apart; their J2000
        // doubles, 2^-23 s apart in the last place, are.
        assert!(arc[1].gap_time_s.unwrap() - arc[0].gap_time_s.unwrap() > 0.1);
        let actual = detect_cycle_slips(&arc, options).expect("valid cycle-slip arc");
        assert!(!actual[1].reasons.contains(&SlipReason::DataGap));
        // Without the exact epoch on both sides, the seconds decide.
        arc[0].gap_epoch = None;
        let actual = detect_cycle_slips(&arc, options).expect("valid cycle-slip arc");
        assert!(actual[1].reasons.contains(&SlipReason::DataGap));
    }

    #[test]
    fn unusable_dual_frequency_row_does_not_hide_later_data_gap() {
        let mut arc = oracle_arc();
        arc.truncate(3);
        arc[0].gap_time_s = Some(0.0);
        arc[1].phi1_cycles = None;
        arc[1].phi2_cycles = None;
        arc[1].p1_m = None;
        arc[1].p2_m = None;
        arc[1].gap_time_s = Some(100.0);
        arc[2].gap_time_s = Some(350.0);

        let actual =
            detect_cycle_slips(&arc, CycleSlipOptions::default()).expect("valid cycle-slip arc");
        assert!(!actual[1].skipped);
        assert_eq!(actual[1].gf_m, None);
        assert_eq!(actual[1].mw_m, None);
        assert!(actual[2].reasons.contains(&SlipReason::DataGap));
    }

    /// Regression lock on the nine-epoch arc. Its windows stop at four, so the
    /// cap is never reached; `tests/hatch_smoothing_oracle.rs` holds the
    /// Orekit reference through the cap.
    #[test]
    fn hatch_smoothing_regression_bits() {
        let actual =
            smooth_code(&oracle_arc(), CycleSlipOptions::default(), 100).expect("valid smoothing");
        let expected = [
            (Some(0x4174689c023d70a4), 1, false),
            (Some(0x417468a1f6000000), 2, false),
            (Some(0x417468a7f7a06d39), 3, false),
            (Some(0x417468ae02b851eb), 4, false),
            (Some(0x417468b41a45a1cb), 1, true),
            (Some(0x417468ba3aac0831), 2, false),
            (Some(0x417468c06ad91687), 1, true),
            (Some(0x417468c6a20c49ba), 2, false),
            (None, 0, false),
        ];

        for (got, (p_smooth, window, reset)) in actual.iter().zip(expected) {
            assert_eq!(b(got.p_smooth_m), p_smooth);
            assert_eq!(got.window, window);
            assert_eq!(got.reset, reset);
        }
    }

    #[test]
    fn hatch_smoothing_accepts_l1_only_arc() {
        let arc: Vec<_> = [(0.0, 10.0, 100.0), (30.0, 12.0, 101.0), (60.0, 15.0, 103.0)]
            .into_iter()
            .map(|(gap_time_s, p1_m, phi1_cycles)| ArcEpoch {
                phi1_cycles: Some(phi1_cycles),
                phi2_cycles: None,
                p1_m: Some(p1_m),
                p2_m: None,
                lli1: Some(0),
                lli2: None,
                f1_hz: Some(C_M_S),
                f2_hz: None,
                gap_time_s: Some(gap_time_s),
                gap_epoch: None,
            })
            .collect();

        let actual =
            smooth_code(&arc, CycleSlipOptions::default(), 100).expect("valid L1-only smoothing");
        // Orekit's filter gives 11.5 m at the documented window 2; its own
        // counter is still 1 at that update and gives the 12 m code.
        let expected = [
            (Some(10.0), 1, false),
            (Some(11.5), 2, false),
            (Some(14.0), 3, false),
        ];

        for (got, (p_smooth_m, window, reset)) in actual.iter().zip(expected) {
            assert_eq!(got.p_smooth_m, p_smooth_m);
            assert_eq!(got.window, window);
            assert_eq!(got.reset, reset);
        }
    }

    #[test]
    fn hatch_smoothing_keeps_band1_state_across_sparse_l2_arc() {
        let f1 = C_M_S;
        let f2 = C_M_S / 2.0;
        let rows = [
            (0.0, 10.0, 100.0, Some(10.0), Some(50.0), Some(f2)),
            (30.0, 12.0, 101.0, None, None, None),
            (60.0, 15.0, 103.0, Some(15.0), Some(51.5), Some(f2)),
        ];
        let arc: Vec<_> = rows
            .into_iter()
            .map(
                |(gap_time_s, p1_m, phi1_cycles, p2_m, phi2_cycles, f2_hz)| ArcEpoch {
                    phi1_cycles: Some(phi1_cycles),
                    phi2_cycles,
                    p1_m: Some(p1_m),
                    p2_m,
                    lli1: Some(0),
                    lli2: Some(0),
                    f1_hz: Some(f1),
                    f2_hz,
                    gap_time_s: Some(gap_time_s),
                    gap_epoch: None,
                },
            )
            .collect();

        let actual =
            smooth_code(&arc, CycleSlipOptions::default(), 100).expect("valid mixed smoothing");
        let expected = [
            (Some(10.0), 1, false),
            (Some(11.5), 2, false),
            (Some(14.0), 3, false),
        ];

        for (got, (p_smooth_m, window, reset)) in actual.iter().zip(expected) {
            assert_eq!(got.p_smooth_m, p_smooth_m);
            assert_eq!(got.window, window);
            assert_eq!(got.reset, reset);
        }
    }

    /// Regression lock: a cap of zero is treated as one, so every output is
    /// the epoch's own code with a window of one.
    #[test]
    fn hatch_window_cap_zero_clamps_to_minimum() {
        let arc = oracle_arc();
        let slips = [false, false, false, false, true, false, true, false];
        for cap in [0, 1] {
            let single = smooth_code(&arc, CycleSlipOptions::default(), cap).unwrap();
            let iono_free = smooth_iono_free_code(&arc, CycleSlipOptions::default(), cap).unwrap();
            for (i, epoch) in arc.iter().enumerate().take(8) {
                assert_eq!(
                    (b(single[i].p_smooth_m), single[i].window, single[i].reset),
                    (b(epoch.p1_m), MIN_HATCH_WINDOW_CAP, slips[i]),
                    "cap {cap} epoch {i}"
                );
                let p_if = combinations::ionosphere_free(
                    epoch.p1_m.unwrap(),
                    epoch.p2_m.unwrap(),
                    epoch.f1_hz.unwrap(),
                    epoch.f2_hz.unwrap(),
                )
                .unwrap();
                assert_eq!(
                    (
                        b(iono_free[i].p_smooth_m),
                        iono_free[i].window,
                        iono_free[i].reset
                    ),
                    (Some(p_if.to_bits()), MIN_HATCH_WINDOW_CAP, slips[i]),
                    "cap {cap} epoch {i}"
                );
            }
            assert_eq!((single[8].p_smooth_m, single[8].window), (None, 0));
            assert_eq!((iono_free[8].p_smooth_m, iono_free[8].window), (None, 0));
        }
    }

    #[test]
    fn hatch_smoothers_divide_the_overflowing_numerator_once() {
        // Regression lock for codes 5q, 5q, 2q with q = 2^1021 m and constant
        // phase on both bands. At window three, (2q + 2 * 5q) / 3 is exactly
        // 4q even though the numerator overflows. The two-quotient update
        // gives the predecessor of 4q.
        let q = f64::from_bits(0x7fc0_0000_0000_0000);
        let arc = [5.0 * q, 5.0 * q, 2.0 * q].map(|code| ArcEpoch {
            phi1_cycles: Some(1.0),
            phi2_cycles: Some(0.5),
            p1_m: Some(code),
            p2_m: Some(code),
            lli1: None,
            lli2: None,
            f1_hz: Some(C_M_S),
            f2_hz: Some(C_M_S / 2.0),
            gap_time_s: None,
            gap_epoch: None,
        });
        let options = CycleSlipOptions {
            mw_threshold_cycles: f64::MAX,
            ..Default::default()
        };
        let single = smooth_code(&arc, options, 100).unwrap();
        let dual = smooth_iono_free_code(&arc, options, 100).unwrap();
        let expected = (Some(0x7fe0_0000_0000_0000), 3, false);
        assert_eq!(
            (b(single[2].p_smooth_m), single[2].window, single[2].reset),
            expected
        );
        assert_eq!(
            (b(dual[2].p_smooth_m), dual[2].window, dual[2].reset),
            expected
        );
    }

    #[test]
    fn hatch_update_recovers_from_an_overflowing_intermediate() {
        // Regression lock for the exact recovery. Codes at MAX under a constant
        // phase overflow P + (n - 1) S from window 2 on; each exact update
        // (MAX + (n - 1) MAX) / n is MAX.
        let epoch = |t: f64, p1_m: f64, phi1_cycles: f64| ArcEpoch {
            phi1_cycles: Some(phi1_cycles),
            phi2_cycles: None,
            p1_m: Some(p1_m),
            p2_m: None,
            lli1: None,
            lli2: None,
            f1_hz: Some(C_M_S),
            f2_hz: None,
            gap_time_s: Some(t),
            gap_epoch: None,
        };
        let arc = [0.0, 30.0, 60.0].map(|t| epoch(t, f64::MAX, 1.0));
        let actual = smooth_code(&arc, CycleSlipOptions::default(), 100).unwrap();
        assert_eq!(
            windows_bits(&actual),
            [
                (f64::MAX.to_bits(), 1),
                (f64::MAX.to_bits(), 2),
                (f64::MAX.to_bits(), 3)
            ]
        );

        // The phase step from -x to x m overflows for x = 1e308. With codes -x
        // and x the update at window 2 is (x + (-x + 2x)) / 2 = x.
        let x = 1e308;
        let arc = [epoch(0.0, -x, -x), epoch(30.0, x, x)];
        let actual = smooth_code(&arc, CycleSlipOptions::default(), 100).unwrap();
        assert_eq!(
            windows_bits(&actual),
            [((-x).to_bits(), 1), (x.to_bits(), 2)]
        );

        // An update past MAX, here (MAX + (MAX + (x - 0.5))) / 2, has no
        // binary64 value.
        let arc = [epoch(0.0, f64::MAX, 0.5), epoch(30.0, f64::MAX, x)];
        assert_eq!(
            smooth_code(&arc, CycleSlipOptions::default(), 100),
            Err(CarrierPhaseError::InvalidObservation)
        );
        assert_eq!(
            hatch_mean(f64::MAX, x, f64::MAX, 0.5, 2.0).to_bits(),
            f64::INFINITY.to_bits()
        );
        // (-x + 2 (-x + (x - -x))) / 3 = x / 3, rounded once.
        assert_eq!(
            hatch_mean(-x, x, -x, -x, 3.0).to_bits(),
            (x / 3.0).to_bits()
        );
    }

    fn windows_bits(results: &[SmoothCodeResult]) -> Vec<(u64, usize)> {
        results
            .iter()
            .map(|r| (r.p_smooth_m.unwrap().to_bits(), r.window))
            .collect()
    }

    /// Regression lock on the nine-epoch arc, as for the single-frequency lock.
    #[test]
    fn ionosphere_free_hatch_smoothing_regression_bits() {
        let actual = smooth_iono_free_code(&oracle_arc(), CycleSlipOptions::default(), 100)
            .expect("valid smoothing");
        let expected = [
            (
                Some(0x4174689c0a4cab98),
                Some(0x4174689c0a4cab98),
                Some(0x41746197d93b3cb8),
                1,
                false,
            ),
            (
                Some(0x417468a1f8be0028),
                Some(0x417468a1f195bb1b),
                Some(0x4174619dced4d654),
                2,
                false,
            ),
            (
                Some(0x417468a7fbcfc0cf),
                Some(0x417468a80059a882),
                Some(0x417461a3cfa1a322),
                3,
                false,
            ),
            (
                Some(0x417468ae0479118a),
                Some(0x417468adfa7503c6),
                Some(0x417461a9dba1a31e),
                4,
                false,
            ),
            (
                Some(0x417468b421b7b0f7),
                Some(0x417468b421b7b0f7),
                Some(0x417461b021565566),
                1,
                true,
            ),
            (
                Some(0x417468ba3c0eec2c),
                Some(0x417468ba33ffc0f9),
                Some(0x417461b643bcbbce),
                2,
                false,
            ),
            (
                Some(0x417468c0711ef759),
                Some(0x417468c0711ef759),
                Some(0x417461bc71565566),
                1,
                true,
            ),
            (
                Some(0x417468c6a35fe7f0),
                Some(0x417468c69cd40bb8),
                Some(0x417461c2aa232235),
                2,
                false,
            ),
            (None, None, None, 0, false),
        ];

        for (got, (p_smooth, p_if, l_if, window, reset)) in actual.iter().zip(expected) {
            assert_eq!(b(got.p_smooth_m), p_smooth);
            assert_eq!(b(got.p_if_m), p_if);
            assert_eq!(b(got.l_if_m), l_if);
            assert_eq!(got.window, window);
            assert_eq!(got.reset, reset);
        }
    }
}
